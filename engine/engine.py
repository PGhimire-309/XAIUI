"""The Explanation Engine — model-agnostic orchestration of SHAP, LIME, DiCE.

CF strategy (three-tier chain, each bounded by a timeout):
  1. Genetic  — accepts proximity/diversity weights; do NOT pass permitted_range
                (triggers a known broadcast bug when combined with features_to_vary).
  2. Random   — accepts only the core parameters; proximity/diversity are ignored.
  3. KD-Tree  — same core parameters; returns real training points.
Every candidate is post-filtered by _is_plausible() because DiCE's internal
permitted_range enforcement is unreliable for continuous features.
"""

import threading
import warnings

import dice_ml
import lime.lime_tabular
import numpy as np
import pandas as pd
import shap

from config import (
    FEATURE_NAMES, FEATURE_DISPLAY, NUM_TOP_FACTORS,
    FEATURES_TO_VARY, PERMITTED_RANGES,
    CF_RAISE_OFFSET, CF_LOWER_OFFSET, CF_MAX_VALUE, CF_MIN_VALUE, CF_TOTAL,
    CF_GENETIC_TIMEOUT, CF_RANDOM_TIMEOUT,
)
from .schema import (
    ExplanationSchema, PredictionBlock, KeyFactor, CounterfactualBlock,
)
from .narrative import generate_summary, counterfactual_narrative

warnings.filterwarnings("ignore")


def _fmt_usd(v: float) -> str:
    return f"${v * 100_000:,.0f}"


def _call_with_timeout(fn, seconds):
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


class ExplanationEngine:

    def __init__(self, model, background, train_full):
        self.model = model
        self.background = background
        self.feature_names = FEATURE_NAMES
        self.train_full = train_full

        # SHAP
        self.shap_explainer = shap.Explainer(
            model.predict, background, feature_names=FEATURE_NAMES
        )

        # LIME
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=background.values,
            feature_names=FEATURE_NAMES,
            mode="regression",
            discretize_continuous=True,
            random_state=42,
        )

        # DiCE — three method instances
        dice_data = dice_ml.Data(
            dataframe=train_full,
            continuous_features=FEATURE_NAMES,
            outcome_name="target",
        )
        dice_model = dice_ml.Model(
            model=model, backend="sklearn", model_type="regressor",
        )
        self.dice_genetic = dice_ml.Dice(dice_data, dice_model, method="genetic")
        self.dice_random  = dice_ml.Dice(dice_data, dice_model, method="random")
        self.dice_kdtree  = dice_ml.Dice(dice_data, dice_model, method="kdtree")

    # ------------------------------------------------------------------
    # SHAP (unchanged)
    # ------------------------------------------------------------------
    def _shap_values(self, instance_df):
        sv = self.shap_explainer(instance_df)
        vals = sv.values[0]
        base = float(np.ravel(sv.base_values)[0])
        return vals, base

    # ------------------------------------------------------------------
    # LIME (unchanged)
    # ------------------------------------------------------------------
    def _lime_weights(self, instance_array):
        try:
            exp = self.lime_explainer.explain_instance(
                data_row=instance_array.flatten(),
                predict_fn=self.model.predict,
                num_features=NUM_TOP_FACTORS,
            )
            return [{"feature": f, "weight": w} for f, w in exp.as_list()]
        except Exception as e:
            print(f"[LIME] failed: {e}")
            return []

    # ------------------------------------------------------------------
    # CFE helpers
    # ------------------------------------------------------------------
    def _deduplicate_cfs(self,cfs):
        seen_changes = set()
        seen_outcome = set()
        result = []
        for cf in cfs:
            # Signature of the change set
            change_sig = tuple(
                sorted((c["feature"], round(c["to"], 3)) for c in cf.changes)
            )
            # Signature of the outcome (rounded to $100 to catch plateaus)
            outcome_sig = round(cf.new_prediction, 2)

            if change_sig in seen_changes or outcome_sig in seen_outcome:
                print(f"[dedup] dropped duplicate CF ({change_sig}, "
                    f"outcome={outcome_sig})")
                continue

            seen_changes.add(change_sig)
            seen_outcome.add(outcome_sig)
            result.append(cf)
        return result

    def _is_plausible(self, block):
        for ch in block.changes:
            feat, new_val = ch["feature"], ch["to"]
            if feat in PERMITTED_RANGES:
                lo, hi = PERMITTED_RANGES[feat]
                if not (lo - 1e-6 <= new_val <= hi + 1e-6):
                    return False
        rooms_new = next(
            (c["to"] for c in block.changes if c["feature"] == "AveRooms"), None
        )
        bed_new = next(
            (c["to"] for c in block.changes if c["feature"] == "AveBedrms"), None
        )
        if rooms_new is not None and bed_new is not None and bed_new > rooms_new:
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
            for feat in FEATURES_TO_VARY:
                orig = float(instance_df.iloc[0][feat])
                new = float(row[feat])
                if abs(orig - new) > 0.05:
                    changes.append({
                        "feature": feat,
                        "from": round(orig, 2),
                        "to": round(new, 2),
                    })
            if not changes:
                continue

            new_pred = float(
                self.model.predict(pd.DataFrame([row[FEATURE_NAMES]]))[0]
            )
            block = CounterfactualBlock(
                changes=changes,
                new_prediction=new_pred,
                narrative=counterfactual_narrative(changes, new_pred),
                direction=direction_label,
            )
            if self._is_plausible(block):
                blocks.append(block)
            else:
                print(f"[filter/{direction_label}] rejected implausible CF")
        return blocks

    # ------------------------------------------------------------------
    # CFE — method-specific calls (the critical fix)
    # ------------------------------------------------------------------
    def _run_genetic(self, instance_df, desired_range, direction_label):
        """Genetic accepts proximity/diversity. NO permitted_range (broadcast bug)."""
        lo, hi = desired_range
        if hi <= lo + 0.01:
            return []
        try:
            cf = self.dice_genetic.generate_counterfactuals(
                query_instances=instance_df,
                total_CFs=max(CF_TOTAL, 3),
                desired_range=[float(lo), float(hi)],
                features_to_vary=FEATURES_TO_VARY,
                # permitted_range deliberately omitted — see module docstring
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
        """Random accepts only core params. proximity/diversity are ignored."""
        lo, hi = desired_range
        if hi <= lo + 0.01:
            return []
        try:
            cf = self.dice_random.generate_counterfactuals(
                query_instances=instance_df,
                total_CFs=max(CF_TOTAL, 3),
                desired_range=[float(lo), float(hi)],
                features_to_vary=FEATURES_TO_VARY,
                permitted_range=PERMITTED_RANGES,
            )
        except Exception as e:
            print(f"[DiCE-random/{direction_label}] {e}")
            return []
        blocks = self._parse_dice_result(cf, instance_df, direction_label)
        if blocks:
            print(f"[DiCE-random/{direction_label}] {len(blocks)} plausible CFs")
        return blocks

    def _run_kdtree(self, instance_df, desired_range, direction_label):
        """KD-Tree accepts only core params. proximity/diversity are ignored."""
        lo, hi = desired_range
        if hi <= lo + 0.01:
            return []
        try:
            cf = self.dice_kdtree.generate_counterfactuals(
                query_instances=instance_df,
                total_CFs=max(CF_TOTAL, 3),
                desired_range=[float(lo), float(hi)],
                features_to_vary=FEATURES_TO_VARY,
                permitted_range=PERMITTED_RANGES,
            )
        except Exception as e:
            print(f"[DiCE-kdtree/{direction_label}] {e}")
            return []
        blocks = self._parse_dice_result(cf, instance_df, direction_label)
        if blocks:
            print(f"[DiCE-kdtree/{direction_label}] {len(blocks)} plausible CFs")
        return blocks

    def _directional_cf(self, instance_df, current, direction):
        if direction == "raise":
            hi = min(current + CF_RAISE_OFFSET[1], CF_MAX_VALUE - 0.05)
            lo = max(current + CF_RAISE_OFFSET[0], CF_MIN_VALUE + 0.01)
        else:
            lo = max(current + CF_LOWER_OFFSET[0], CF_MIN_VALUE + 0.01)
            hi = min(current + CF_LOWER_OFFSET[1], CF_MAX_VALUE - 0.05)

        if hi <= lo + 0.05:
            print(f"[directional/{direction}] degenerate range ({lo:.3f}, {hi:.3f})")
            return []
        desired = (lo, hi)

        # 1. Genetic (capped)
        r = _call_with_timeout(
            lambda: self._run_genetic(instance_df, desired, direction),
            seconds=CF_GENETIC_TIMEOUT,
        )
        if r:
            return r

        # 2. Random (fast)
        r = _call_with_timeout(
            lambda: self._run_random(instance_df, desired, direction),
            seconds=CF_RANDOM_TIMEOUT,
        )
        if r:
            return r

        # 3. KD-Tree (real data points)
        r = _call_with_timeout(
            lambda: self._run_kdtree(instance_df, desired, direction),
            seconds=CF_RANDOM_TIMEOUT,
        )
        if r:
            return r

        return []

    def _wide_range_fallback(self, instance_df, current):
        for dice_obj, name, runner in [
            (self.dice_random, "random", self._run_random),
            (self.dice_kdtree, "kdtree", self._run_kdtree),
        ]:
            try:
                cf = dice_obj.generate_counterfactuals(
                    query_instances=instance_df,
                    total_CFs=max(6, CF_TOTAL * 3),
                    desired_range=[float(CF_MIN_VALUE), float(CF_MAX_VALUE)],
                    features_to_vary=FEATURES_TO_VARY,
                    permitted_range=PERMITTED_RANGES,
                )
            except Exception as e:
                print(f"[wide/{name}] {e}")
                continue

            blocks = self._parse_dice_result(cf, instance_df, "wide")
            for b in blocks:
                b.direction = "raise" if b.new_prediction > current else "lower"
            raise_blocks = [b for b in blocks if b.direction == "raise"][:CF_TOTAL]
            lower_blocks = [b for b in blocks if b.direction == "lower"][:CF_TOTAL]
            result = raise_blocks + lower_blocks
            if result:
                print(f"[wide/{name}] produced {len(result)} CFs")
                return result
        return []

    def _compute_counterfactuals(self, instance_df):
        current = float(self.model.predict(instance_df)[0])
        print(f"[CF] current prediction = {current:.3f}")

        raise_cfs = self._directional_cf(instance_df, current, "raise")
        lower_cfs = self._directional_cf(instance_df, current, "lower")

        # Per-direction wide fallback (recover whichever side is empty)
        if not raise_cfs or not lower_cfs:
            print("[CF] one direction empty — running wide fallback")
            wide = self._wide_range_fallback(instance_df, current)

            if not raise_cfs:
                raise_cfs = [c for c in wide if c.direction == "raise"]
                if raise_cfs:
                    print(f"[CF] wide fallback recovered {len(raise_cfs)} raise CFs")

            if not lower_cfs:
                lower_cfs = [c for c in wide if c.direction == "lower"]
                if lower_cfs:
                    print(f"[CF] wide fallback recovered {len(lower_cfs)} lower CFs")

        if not raise_cfs and not lower_cfs:
            print("[CF] WARNING: no counterfactuals generated for this instance.")
            return []

        # Deduplicate per direction so we never show the same story twice
        raise_cfs = self._deduplicate_cfs(raise_cfs)
        lower_cfs = self._deduplicate_cfs(lower_cfs)

        combined = raise_cfs + lower_cfs
        print(f"[CF] final: {len(raise_cfs)} raise, {len(lower_cfs)} lower "
            f"({len(combined)} total after dedup)")
        return combined

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def generate(self, instance_df: pd.DataFrame) -> ExplanationSchema:
        instance = instance_df[FEATURE_NAMES].iloc[[0]].copy()
        pred_value = float(self.model.predict(instance)[0])
        shap_vals, _ = self._shap_values(instance)

        factors = []
        for i, feat in enumerate(FEATURE_NAMES):
            sv = float(shap_vals[i])
            raw = float(instance.iloc[0][feat])
            col = self.background[feat].values
            pct = float((col < raw).mean() * 100) if len(col) else None
            factors.append(KeyFactor(
                feature=feat,
                display_name=FEATURE_DISPLAY.get(feat, feat),
                shap_value=sv,
                direction="increases" if sv >= 0 else "decreases",
                raw_value=raw,
                percentile=pct,
            ))
        factors.sort(key=lambda kf: abs(kf.shap_value), reverse=True)
        key_factors = factors[:NUM_TOP_FACTORS]

        lime_weights = self._lime_weights(instance.values)
        counterfactuals = self._compute_counterfactuals(instance)
        summary = generate_summary(pred_value, key_factors)

        return ExplanationSchema(
            prediction=PredictionBlock(
                value=pred_value,
                display_value=_fmt_usd(pred_value),
            ),
            summary_narrative=summary,
            key_factors=key_factors,
            counterfactuals=counterfactuals,
            lime_weights=lime_weights,
        )