"""
The engine is responsible for:
- Generating SHAP explanations
- Generating LIME explanations
- Generating counterfactuals
- Creating narrative summaries
"""

import threading
import warnings

import dice_ml
import lime.lime_tabular
import numpy as np
import pandas as pd
import shap

from config import CF_GENETIC_TIMEOUT, CF_RANDOM_TIMEOUT
from profiles.base import DatasetProfile
from .schema import (
    ExplanationSchema, PredictionBlock, KeyFactor, CounterfactualBlock,
)
from .narrative import generate_summary, counterfactual_narrative

warnings.filterwarnings("ignore")


#helpr_fucntions


def _call_with_timeout(fn, seconds):
    """Run fn() with a hard timeout. Returns None on timeout (daemon thread)."""
    result = {"value": None, "error": None, "done": False}

    def target():
        try:
            result["value"] = fn()
        except Exception as e:
            result["error"] = e
        finally:
            result["done"] = True

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)

    if not result["done"]:
        return None
    if result["error"]:
        raise result["error"]
    return result["value"]


def _deduplicate_cfs(cfs):
    """Drop CFs that share either the same changes or the same outcome."""
    seen_changes = set()
    seen_outcome = set()
    result = []

    for cf in cfs:
        change_sig = tuple(
            sorted((c["feature"], round(c["to"], 3)) for c in cf.changes)
        )
        outcome_sig = round(cf.new_prediction, 2)

        if change_sig in seen_changes or outcome_sig in seen_outcome:
            print(f"[dedup] dropped duplicate CF "
                  f"(changes={change_sig}, outcome={outcome_sig})")
            continue

        seen_changes.add(change_sig)
        seen_outcome.add(outcome_sig)
        result.append(cf)

    return result


 
# The engine
 
class ExplanationEngine:

    def __init__(self, model, background, train_full, profile: DatasetProfile):
        self.model = model
        self.background = background
        self.train_full = train_full
        self.profile = profile
        self.feature_names = profile.feature_names

        # SHAP
        self.shap_explainer = shap.Explainer(
            model.predict, background, feature_names=self.feature_names
        )

        # LIME
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=background.values,
            feature_names=self.feature_names,
            mode="regression",
            discretize_continuous=True,
            random_state=42,
        )

        # DiCE — three method instances
        dice_data = dice_ml.Data(
            dataframe=train_full,
            continuous_features=self.feature_names,
            outcome_name=profile.target_name,
        )
        dice_model = dice_ml.Model(
            model=model, backend="sklearn", model_type="regressor",
        )
        self.dice_genetic = dice_ml.Dice(dice_data, dice_model, method="genetic")
        self.dice_random  = dice_ml.Dice(dice_data, dice_model, method="random")
        self.dice_kdtree  = dice_ml.Dice(dice_data, dice_model, method="kdtree")

    # SHAP
    def _shap_values(self, instance_df):
        sv = self.shap_explainer(instance_df)
        vals = sv.values[0]
        base = float(np.ravel(sv.base_values)[0])
        return vals, base
    # LIME
    def _lime_weights(self, instance_array):
        try:
            exp = self.lime_explainer.explain_instance(
                data_row=instance_array.flatten(),
                predict_fn=self.model.predict,
                num_features=self.profile.num_top_factors,
            )
            return [{"feature": f, "weight": w} for f, w in exp.as_list()]
        except Exception as e:
            print(f"[LIME] failed: {e}")
            return []

    # CFE — plausibility
    def _is_plausible(self, block) -> bool:
        # Bounds check
        for ch in block.changes:
            feat, new_val = ch["feature"], ch["to"]
            if feat in self.profile.permitted_ranges:
                lo, hi = self.profile.permitted_ranges[feat]
                if not (lo - 1e-6 <= new_val <= hi + 1e-6):
                    return False
        # Domain constraints
        for constraint in self.profile.domain_constraints:
            if not constraint(block):
                return False
        return True

    def _parse_dice_result(self, cf, instance_df, direction_label):
        if not cf.cf_examples_list:
            return []
        cf_df = cf.cf_examples_list[0].final_cfs_df
        if cf_df is None or cf_df.empty:
            return []

        blocks = []
        for _, row in cf_df.iterrows():
            changes = []
            for feat in self.profile.features_to_vary:
                orig = float(instance_df.iloc[0][feat])
                new = float(row[feat])
                if abs(orig - new) > 1e-4:
                    changes.append({
                        "feature": feat,
                        "from": round(orig, 2),
                        "to": round(new, 2),
                    })
            if not changes:
                continue

            new_pred = float(
                self.model.predict(pd.DataFrame([row[self.feature_names]]))[0]
            )
            block = CounterfactualBlock(
                changes=changes,
                new_prediction=new_pred,
                narrative=counterfactual_narrative(changes, new_pred, self.profile),
                direction=direction_label,
            )
            if self._is_plausible(block):
                blocks.append(block)
            else:
                print(f"[filter/{direction_label}] rejected implausible CF")
        return blocks

      
    # CFE — per-method runners
      
    def _run_genetic(self, instance_df, desired_range, direction_label):
        lo, hi = desired_range
        if hi <= lo + 0.01:
            return []
        try:
            cf = self.dice_genetic.generate_counterfactuals(
                query_instances=instance_df,
                total_CFs=max(self.profile.cf_total, 3),
                desired_range=[float(lo), float(hi)],
                features_to_vary=self.profile.features_to_vary,
                # permitted_range intentionally omitted (broadcast bug)
                proximity_weight=0.6,
                diversity_weight=1.2,
            )
        except Exception as e:
            print(f"[DiCE-genetic/{direction_label}] {e}")
            return []
        blocks = self._parse_dice_result(cf, instance_df, direction_label)
        if blocks:
            print(f"[DiCE-genetic/{direction_label}] {len(blocks)} plausible CFs")
        return blocks

    def _run_random(self, instance_df, desired_range, direction_label):
        lo, hi = desired_range
        if hi <= lo + 0.01:
            return []
        try:
            cf = self.dice_random.generate_counterfactuals(
                query_instances=instance_df,
                total_CFs=max(self.profile.cf_total, 3),
                desired_range=[float(lo), float(hi)],
                features_to_vary=self.profile.features_to_vary,
                permitted_range=self.profile.permitted_ranges,
            )
        except Exception as e:
            print(f"[DiCE-random/{direction_label}] {e}")
            return []
        blocks = self._parse_dice_result(cf, instance_df, direction_label)
        if blocks:
            print(f"[DiCE-random/{direction_label}] {len(blocks)} plausible CFs")
        return blocks

    def _run_kdtree(self, instance_df, desired_range, direction_label):
        lo, hi = desired_range
        if hi <= lo + 0.01:
            return []
        try:
            cf = self.dice_kdtree.generate_counterfactuals(
                query_instances=instance_df,
                total_CFs=max(self.profile.cf_total, 3),
                desired_range=[float(lo), float(hi)],
                features_to_vary=self.profile.features_to_vary,
                permitted_range=self.profile.permitted_ranges,
            )
        except Exception as e:
            print(f"[DiCE-kdtree/{direction_label}] {e}")
            return []
        blocks = self._parse_dice_result(cf, instance_df, direction_label)
        if blocks:
            print(f"[DiCE-kdtree/{direction_label}] {len(blocks)} plausible CFs")
        return blocks

      
    # CFE — orchestration
      
    def _directional_cf(self, instance_df, current, direction):
        p = self.profile
        if direction == "raise":
            hi = min(current + p.cf_raise_offset[1], p.cf_max_value - 0.05)
            lo = max(current + p.cf_raise_offset[0], p.cf_min_value + 0.01)
        else:
            lo = max(current + p.cf_lower_offset[0], p.cf_min_value + 0.01)
            hi = min(current + p.cf_lower_offset[1], p.cf_max_value - 0.05)

        if hi <= lo + 0.05:
            print(f"[directional/{direction}] degenerate range ({lo:.3f}, {hi:.3f})")
            return []
        desired = (lo, hi)

        r = _call_with_timeout(
            lambda: self._run_genetic(instance_df, desired, direction),
            seconds=CF_GENETIC_TIMEOUT,
        )
        if r:
            return r

        r = _call_with_timeout(
            lambda: self._run_random(instance_df, desired, direction),
            seconds=CF_RANDOM_TIMEOUT,
        )
        if r:
            return r

        r = _call_with_timeout(
            lambda: self._run_kdtree(instance_df, desired, direction),
            seconds=CF_RANDOM_TIMEOUT,
        )
        if r:
            return r

        return []

    def _wide_range_fallback(self, instance_df, current):
        for dice_obj, name in [
            (self.dice_random, "random"),
            (self.dice_kdtree, "kdtree"),
        ]:
            try:
                cf = dice_obj.generate_counterfactuals(
                    query_instances=instance_df,
                    total_CFs=max(6, self.profile.cf_total * 3),
                    desired_range=[
                        float(self.profile.cf_min_value),
                        float(self.profile.cf_max_value),
                    ],
                    features_to_vary=self.profile.features_to_vary,
                    permitted_range=self.profile.permitted_ranges,
                )
            except Exception as e:
                print(f"[wide/{name}] {e}")
                continue
            blocks = self._parse_dice_result(cf, instance_df, "wide")
            for b in blocks:
                b.direction = "raise" if b.new_prediction > current else "lower"
            raise_b = [b for b in blocks if b.direction == "raise"][:self.profile.cf_total]
            lower_b = [b for b in blocks if b.direction == "lower"][:self.profile.cf_total]
            result = raise_b + lower_b
            if result:
                print(f"[wide/{name}] produced {len(result)} CFs")
                return result
        return []

    def _compute_counterfactuals(self, instance_df):
        current = float(self.model.predict(instance_df)[0])
        print(f"[CF] current prediction = {current:.3f}")

        raise_cfs = self._directional_cf(instance_df, current, "raise")
        lower_cfs = self._directional_cf(instance_df, current, "lower")

        if not raise_cfs or not lower_cfs:
            print("[CF] one direction empty — running wide fallback")
            wide = self._wide_range_fallback(instance_df, current)
            if not raise_cfs:
                raise_cfs = [c for c in wide if c.direction == "raise"]
                if raise_cfs:
                    print(f"[CF] wide recovered {len(raise_cfs)} raise CFs")
            if not lower_cfs:
                lower_cfs = [c for c in wide if c.direction == "lower"]
                if lower_cfs:
                    print(f"[CF] wide recovered {len(lower_cfs)} lower CFs")

        if not raise_cfs and not lower_cfs:
            print("[CF] WARNING: no counterfactuals generated for this instance.")
            return []

        raise_cfs = _deduplicate_cfs(raise_cfs)
        lower_cfs = _deduplicate_cfs(lower_cfs)

        print(f"[CF] final: {len(raise_cfs)} raise, {len(lower_cfs)} lower")
        return raise_cfs + lower_cfs

      
      
    def generate(self, instance_df: pd.DataFrame) -> ExplanationSchema:
        instance = instance_df[self.feature_names].iloc[[0]].copy()
        pred_value = float(self.model.predict(instance)[0])
        shap_vals, _ = self._shap_values(instance)

        factors = []
        for i, feat in enumerate(self.feature_names):
            sv = float(shap_vals[i])
            raw = float(instance.iloc[0][feat])
            col = self.background[feat].values
            pct = float((col < raw).mean() * 100) if len(col) else None
            factors.append(KeyFactor(
                feature=feat,
                display_name=self.profile.feature_display.get(feat, feat),
                shap_value=sv,
                direction="increases" if sv >= 0 else "decreases",
                raw_value=raw,
                percentile=pct,
            ))
        factors.sort(key=lambda kf: abs(kf.shap_value), reverse=True)
        key_factors = factors[:self.profile.num_top_factors]

        lime_weights = self._lime_weights(instance.values)
        counterfactuals = self._compute_counterfactuals(instance)
        summary = generate_summary(pred_value, key_factors, self.profile)

        return ExplanationSchema(
            prediction=PredictionBlock(
                value=pred_value,
                display_value=self.profile.format_target(pred_value),
            ),
            summary_narrative=summary,
            key_factors=key_factors,
            counterfactuals=counterfactuals,
            lime_weights=lime_weights,
        )