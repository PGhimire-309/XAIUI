"""The Explanation Engine — model-agnostic orchestration of SHAP, LIME, DiCE.

CF strategy (no genetic search):
  1. Try a directional random search (raise, then lower).
  2. If both fail, run a wide-range random search across the full target
     space and label each CF by its actual direction.
"""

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
)
from .schema import (
    ExplanationSchema, PredictionBlock, KeyFactor, CounterfactualBlock,
)
from .narrative import generate_summary, counterfactual_narrative

warnings.filterwarnings("ignore")


def _fmt_usd(v: float) -> str:
    return f"${v * 100_000:,.0f}"


class ExplanationEngine:

    def __init__(self, model, background, train_full):
        self.model = model
        self.background = background
        self.feature_names = FEATURE_NAMES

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

        # DiCE — single random-method instance, regressor explicitly declared
        dice_data = dice_ml.Data(
            dataframe=train_full,
            continuous_features=FEATURE_NAMES,
            outcome_name="target",
        )
        dice_model = dice_ml.Model(
            model=model,
            backend="sklearn",
            model_type="regressor",
        )
        self.dice = dice_ml.Dice(dice_data, dice_model, method="random")

    # ------------------------------------------------------------------
    # SHAP
    # ------------------------------------------------------------------
    def _shap_values(self, instance_df):
        sv = self.shap_explainer(instance_df)
        vals = sv.values[0]
        base = float(np.ravel(sv.base_values)[0])
        return vals, base

    # ------------------------------------------------------------------
    # LIME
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
    # Counterfactuals — helpers
    # ------------------------------------------------------------------
    def _permitted_ranges_for(self, instance_df):
        """Expand each range to include the instance's actual value."""
        ranges = {}
        for feat, (lo, hi) in PERMITTED_RANGES.items():
            orig = float(instance_df.iloc[0][feat])
            ranges[feat] = [float(min(lo, orig)), float(max(hi, orig))]
        return ranges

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
                if abs(orig - new) > 1e-4:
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
            blocks.append(CounterfactualBlock(
                changes=changes,
                new_prediction=new_pred,
                narrative=counterfactual_narrative(changes, new_pred),
                direction=direction_label,
            ))
        return blocks

    def _run_random(self, instance_df, desired_range, direction_label):
        """One random-method attempt. Returns list (possibly empty)."""
        lo, hi = desired_range
        if hi <= lo + 0.01:
            print(f"[DiCE-{direction_label}] degenerate range "
                  f"({lo:.3f}, {hi:.3f}) — skipping")
            return []

        try:
            cf = self.dice.generate_counterfactuals(
                query_instances=instance_df,
                total_CFs=max(CF_TOTAL, 3),
                desired_range=[float(lo), float(hi)],
                features_to_vary=FEATURES_TO_VARY,
                permitted_range=self._permitted_ranges_for(instance_df),
            )
        except Exception as e:
            print(f"[DiCE-{direction_label}] exception: {e}")
            return []

        blocks = self._parse_dice_result(cf, instance_df, direction_label)
        if blocks:
            print(f"[DiCE-{direction_label}] produced {len(blocks)} CFs")
        return blocks

    def _directional_cf(self, instance_df, current, direction):
        if direction == "raise":
            lo_off, hi_off = CF_RAISE_OFFSET
            lo = min(current + hi_off, CF_MAX_VALUE - 0.05) - 0.10
            hi = min(current + hi_off, CF_MAX_VALUE - 0.05)
        else:
            lo_off, hi_off = CF_LOWER_OFFSET
            lo = max(current + lo_off, CF_MIN_VALUE + 0.01)
            hi = max(lo + 0.10, current + hi_off)

        return self._run_random(instance_df, (lo, hi), direction)

    def _wide_range_fallback(self, instance_df, current):
        """Ask DiCE for diverse CFs across the full range, then label them."""
        try:
            cf = self.dice.generate_counterfactuals(
                query_instances=instance_df,
                total_CFs=max(6, CF_TOTAL * 3),
                desired_range=[float(CF_MIN_VALUE), float(CF_MAX_VALUE)],
                features_to_vary=FEATURES_TO_VARY,
                permitted_range=self._permitted_ranges_for(instance_df),
            )
        except Exception as e:
            print(f"[DiCE-wide] exception: {e}")
            return []

        blocks = self._parse_dice_result(cf, instance_df, "wide")
        for b in blocks:
            b.direction = "raise" if b.new_prediction > current else "lower"

        raise_blocks = [b for b in blocks if b.direction == "raise"][:CF_TOTAL]
        lower_blocks = [b for b in blocks if b.direction == "lower"][:CF_TOTAL]
        result = raise_blocks + lower_blocks
        if result:
            print(f"[DiCE-wide] produced {len(result)} CFs via fallback")
        return result

    def _compute_counterfactuals(self, instance_df):
        current = float(self.model.predict(instance_df)[0])
        print(f"[CF] current prediction = {current:.3f}")

        cfs = []
        cfs += self._directional_cf(instance_df, current, "raise")
        cfs += self._directional_cf(instance_df, current, "lower")

        if not cfs:
            print("[CF] directional attempts empty — trying wide fallback")
            cfs = self._wide_range_fallback(instance_df, current)

        if not cfs:
            print("[CF] WARNING: no counterfactuals generated for this instance.")
        return cfs

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def generate(self, instance_df: pd.DataFrame) -> ExplanationSchema:
        instance = instance_df[FEATURE_NAMES].iloc[[0]].copy()
        pred_value = float(self.model.predict(instance)[0])

        shap_vals, base_value = self._shap_values(instance)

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