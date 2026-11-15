"""Controlli statistici su casi sintetici, senza download o lettura di risultati CSV.

Eseguire con /private/tmp/tesi-review-env/bin/python tools/test_notebook_analysis.py.
Le definizioni vengono eseguite con gli stessi import disponibili nel notebook.
"""

import itertools
import os
import re
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tesi-mpl-tests"))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.multitest import multipletests


CORE_PATH = Path(__file__).with_name("notebook_analysis_core.py")
CORE = {
    "__name__": "notebook_core_under_test",
    "pd": pd,
    "re": re,
    "np": np,
    "stats": stats,
    "plt": plt,
    "sns": sns,
    "Path": Path,
    "combinations": itertools.combinations,
    "multipletests": multipletests,
    "display": lambda *args, **kwargs: None,
    "ALPHA": 0.05,
    "RANDOM_SEED": 42,
    "QUALITY_LOSS_MARGIN": 0.01,
    "OUTPUT_DIR": Path(tempfile.gettempdir()) / "tesi-analysis-test-output",
}
exec(compile(CORE_PATH.read_text(encoding="utf-8"), str(CORE_PATH), "exec"), CORE)
JOINT_PATH = Path(__file__).with_name("notebook_joint_analysis.py")
exec(compile(JOINT_PATH.read_text(), str(JOINT_PATH), "exec"), CORE)


def sample(values, metric="val_f1", run_ids=None):
    """Piccolo campione con identificatori di replica espliciti."""
    return pd.DataFrame({
        "run_id": run_ids if run_ids is not None else [f"run_{i:02d}" for i in range(1, len(values) + 1)],
        metric: values,
    })


def distillation_row(**changes):
    row = {
        "experiment_id": "DeepSeek/EXP_DISTILLATION/D1_SENS/NO_INTUITIONS/voting/EXP_D1_SENS_U20_K3_VOTING",
        "experiment_phase": "Distillation",
        "experiment_label": "Distill Voting U20 K3 no-int",
        "model_family": "DeepSeek",
        "base_strategy": "Voting",
        "strategy": "Distillation+Voting",
        "technique_variant": "No intuitions",
        "uses_intuitions": False,
        "task": "AG News",
        "scenario_id": "same-client-config",
        "run_id": "run_01",
        "cache_family": None,
        "cache_threshold": np.nan,
        "cache_hit_rate": np.nan,
        "distillation_uncertainty_low": 0.4,
        "distillation_uncertainty_high": 0.6,
        "distillation_teacher_rounds": 3,
        "distillation_regularization_c": 0.1,
        "distillation_min_votes_per_class": 2,
        "distillation_retrain_policy": "every_llm_label",
        "distillation_feature_mode": "paper_3",
        "surrogate_decision_rate": 2 / 9,
        "hdh_variant": False,
        "val_f1": 0.8,
    }
    row.update(changes)
    return row


class CompareSamplesTests(unittest.TestCase):
    def compare(self, a, b, metric="val_f1"):
        return CORE["compare_samples"](a, b, metric)

    def test_paired_differences_cancel_common_run_variability(self):
        # La variabilità comune è grande, ma ogni differenza appaiata vale dieci.
        b = sample([1, 100, 200, 500, 1000], "total_fl_time_s")
        a = b.copy()
        a["total_fl_time_s"] += 10
        result = self.compare(a, b, "total_fl_time_s")
        self.assertEqual(result["n_pairs"], 5)
        self.assertAlmostEqual(result["delta"], 10)
        self.assertAlmostEqual(result["difference_q25"], 10)
        self.assertAlmostEqual(result["difference_q75"], 10)
        self.assertEqual(result["n_wins_b"], 5)

    def test_alignment_is_invariant_to_input_order(self):
        a = sample([0.65, 0.72, 0.81, 0.83, 0.75, 0.70])
        b = sample([0.62, 0.76, 0.76, 0.80, 0.74, 0.72])
        first = self.compare(a, b)
        second = self.compare(a.iloc[::-1], b.sample(frac=1, random_state=4))
        self.assertAlmostEqual(first["delta"], np.mean(a.val_f1 - b.val_f1))
        self.assertEqual(first["p_raw"], second["p_raw"])
        self.assertEqual(first["n_wins_a"], second["n_wins_a"])

    def test_a12_direction_and_preference_for_quality_and_cost(self):
        quality = self.compare(sample([0.8, 0.9, 1.0]), sample([0.2, 0.3, 0.4]))
        self.assertEqual(quality["a12"], 1)
        self.assertEqual(quality["effect_a"], 1)
        cost = self.compare(sample([1, 2, 3], "total_fl_time_s"), sample([10, 11, 12], "total_fl_time_s"), "total_fl_time_s")
        self.assertEqual(cost["a12"], 0)
        self.assertEqual(cost["effect_a"], 1)

    def test_identical_constants_are_not_significant(self):
        result = self.compare(sample([0.75] * 5), sample([0.75] * 5))
        self.assertEqual(result["delta"], 0)
        self.assertEqual(result["a12"], 0.5)
        self.assertEqual(result["effect_a"], 0.5)
        for field in ("p_raw", "p_win_a_raw", "p_win_b_raw"):
            with self.subTest(field=field):
                self.assertEqual(result[field], 1)
        self.assertEqual(result["n_ties"], 5)
        self.assertEqual(result["difference_q25"], 0)
        self.assertEqual(result["difference_q75"], 0)

    def test_missing_pairs_count_only_shared_finite_runs(self):
        a = sample([0.8, np.nan, 0.9, np.inf], run_ids=["one", "two", "three", "four"])
        b = sample([0.7, 0.8, 0.85, 0.6], run_ids=["one", "two", "three", "other"])
        result = self.compare(a, b)
        self.assertEqual(result["n_pairs"], 2)
        self.assertAlmostEqual(result["delta"], 0.075)

    def test_duplicate_run_ids_fail_one_to_one_validation(self):
        duplicated = sample([0.7, 0.8], run_ids=["run_01", "run_01"])
        unique = sample([0.6, 0.75])
        with self.assertRaises(ValueError):
            self.compare(duplicated, unique)

    def test_disjoint_runs_do_not_create_paired_evidence(self):
        result = self.compare(sample([0.7, 0.8], run_ids=["a", "b"]), sample([0.6, 0.7], run_ids=["c", "d"]))
        self.assertEqual(result["n_pairs"], 0)
        self.assertTrue(pd.isna(result["p_raw"]))
        self.assertTrue(pd.isna(result["difference_q25"]))

    def test_ties_are_kept_in_denominator(self):
        result = self.compare(sample([.8] * 9 + [.7]), sample([.7] * 10))
        self.assertEqual(result["n_pairs"], 10)
        self.assertEqual(result["n_wins_a"], 9)
        self.assertEqual(result["n_ties"], 1)
        self.assertEqual(result["p_raw"], 22 / 1024)

    def test_prevalence_direction_does_not_follow_outlier_driven_mean(self):
        result = self.compare(sample([.701] * 9 + [.1]), sample([.7] * 10))
        self.assertLess(result["delta"], 0)
        self.assertEqual(result["paired_direction"], "A")
        self.assertEqual(result["n_wins_a"], 9)


class AdjustmentTests(unittest.TestCase):
    def test_holm_preserves_family_size_with_unavailable_comparison(self):
        rows = []
        for family, value in [("A", 0.01), ("A", 0.04), ("A", np.nan), ("B", 0.04)]:
            rows.append({
                "family": family, "metric": "val_f1", "p_raw": value,
            })
        adjusted = CORE["adjust_tests"](pd.DataFrame(rows), ["family", "metric"])
        for field in ["p_holm"]:
            with self.subTest(field=field):
                values = adjusted[field].to_numpy()
                np.testing.assert_allclose(values, [0.03, 0.08, np.nan, 0.04], equal_nan=True)
        self.assertFalse(bool(adjusted.loc[2, "significant"]))

    def test_empty_adjustment_remains_empty(self):
        self.assertTrue(CORE["adjust_tests"](pd.DataFrame(), ["metric"]).empty)


class ConfigurationMatchingTests(unittest.TestCase):
    def prepared(self, rows):
        return CORE["prepare_analysis_data"](pd.DataFrame(rows))

    def test_same_mechanism_matches_across_teacher_names(self):
        base = distillation_row()
        other = distillation_row(model_family="Qwen_32B", experiment_id=base["experiment_id"].replace("DeepSeek", "Qwen_32B"))
        prepared = self.prepared([base, other])
        self.assertEqual(prepared.iloc[0]["match_key"], prepared.iloc[1]["match_key"])

    def test_equal_width_but_different_bounds_do_not_match(self):
        same_block = distillation_row()["experiment_id"] + "_OTHER_BOUNDS"
        prepared = self.prepared([
            distillation_row(),
            distillation_row(distillation_uncertainty_low=0.3, distillation_uncertainty_high=0.5, experiment_id=same_block),
        ])
        self.assertAlmostEqual(prepared.iloc[0]["uncertainty_width"], prepared.iloc[1]["uncertainty_width"])
        self.assertNotEqual(prepared.iloc[0]["match_key"], prepared.iloc[1]["match_key"])

    def test_teacher_and_student_parameters_define_distinct_conditions(self):
        changes = {
            "distillation_teacher_rounds": 4,
            "distillation_regularization_c": 0.2,
            "distillation_min_votes_per_class": 3,
            "distillation_retrain_policy": "different-policy",
            "distillation_feature_mode": "different-features",
            "uses_intuitions": True,
            "base_strategy": "Role",
        }
        base = distillation_row()
        for field, value in changes.items():
            with self.subTest(parameter=field):
                other = distillation_row(**{field: value, "experiment_id": base["experiment_id"] + "_different_" + field})
                prepared = self.prepared([base, other])
                self.assertNotEqual(prepared.iloc[0]["match_key"], prepared.iloc[1]["match_key"])


class WinnerTests(unittest.TestCase):
    def data(self):
        frames = []
        for name, values in [("A", [0.89, 0.90, 0.91]), ("B", [0.79, 0.80, 0.81]), ("C", [0.88, 0.89, 0.90])]:
            frame = sample(values)
            frame["config_id"] = name
            frame["config_label"] = name
            frame["task"] = "AG News"
            frame["scenario_id"] = "same"
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    def comparisons(self, beat_last):
        rows = []
        for a, b, delta, significant in [("A", "B", 0.1, True), ("C", "A", -0.01, beat_last), ("B", "C", -0.09, True)]:
            rows.append({
                "task": "AG News", "scenario_id": "same", "metric": "val_f1",
                "id_a": a, "id_b": b, "label_a": a, "label_b": b,
                "delta": delta, "p_holm": 0.001 if significant else 0.5,
                "significant": significant,
                "paired_direction": "A" if delta > 0 else "B",
            })
        return pd.DataFrame(rows)

    def test_best_mean_requires_significant_victory_against_every_competitor(self):
        groups = ["task", "scenario_id"]
        partial = CORE["winner_summary"](self.data(), self.comparisons(False), groups, metrics=["val_f1"]).iloc[0]
        self.assertEqual(partial["best_by_mean"], "A")
        self.assertNotEqual(partial["statistical_winner"], "A")
        complete = CORE["winner_summary"](self.data(), self.comparisons(True), groups, metrics=["val_f1"]).iloc[0]
        self.assertEqual(complete["statistical_winner"], "A")


class JointProtocolTests(unittest.TestCase):
    def data(self, count=51):
        rows = []
        for config in range(count + 1):
            for seed in range(1, 11):
                original = config == 0
                rows.append({
                    "model_family": "Teacher", "task": "Task", "scenario_id": "fixed",
                    "base_strategy": "Role", "phase": "Original" if original else "Cache",
                    "family": "Original" if original else "C1", "block": "Original" if original else "C1",
                    "config_id": str(config), "config_label": str(config), "run_id": f"run_{seed:02d}",
                    "val_f1": .7 + seed / 10000, "total_fl_time_s": 100 + seed if original else 90 + seed,
                    "total_tokens": 1000 if original else 800, "handoff_rate": 0 if original else .3,
                    "total_surrogate_reasoning_time_s": 0 if original else .1,
                    "cache_threshold": .2, "uncertainty_width": np.nan,
                })
        return pd.DataFrame(rows)

    def test_exact_binomial_tail_matches_combinatorial_enumeration(self):
        import math
        for k in range(11):
            direct = sum(math.comb(10, j) for j in range(k, 11)) / 1024
            self.assertEqual(CORE["exact_success_pvalue"](k, 10), direct)

    def test_holm_51_and_global_204_are_distinct(self):
        data = pd.concat([self.data().assign(task=f"task_{i}") for i in range(4)], ignore_index=True)
        result = CORE["joint_reference_analysis"](data)["tests"]
        np.testing.assert_allclose(result.p_joint_holm_context, 51 / 1024)
        np.testing.assert_allclose(result.p_joint_holm_global, 204 / 1024)
        self.assertTrue(result.supported_in_context.all())
        self.assertFalse(result.supported_globally.any())

    def test_f1_boundary_is_included_and_cost_ties_are_rejected(self):
        data = self.data(1)
        original = data.phase.eq("Original")
        data.loc[original, "val_f1"] = .71
        data.loc[~original, "val_f1"] = .70
        result = CORE["joint_reference_analysis"](data)
        self.assertEqual(result["tests"].iloc[0].n_joint_success, 10)
        data.loc[~original, "val_f1"] = .6999
        result = CORE["joint_reference_analysis"](data)
        self.assertEqual(result["tests"].iloc[0].n_joint_success, 0)
        data.loc[original, "val_f1"] = .7
        data.loc[~original, "val_f1"] = .7
        data.loc[~original, "total_tokens"] = 1000
        result = CORE["joint_reference_analysis"](data)
        self.assertEqual(result["tests"].iloc[0].n_joint_success, 0)

    def test_joint_success_requires_same_seed(self):
        data = self.data(1)
        candidate = data.phase.eq("Cache")
        first = candidate & data.run_id.le("run_05")
        second = candidate & ~data.run_id.le("run_05")
        data.loc[first, "total_fl_time_s"] = 120
        data.loc[second, "total_tokens"] = 1200
        result = CORE["joint_reference_analysis"](data)["tests"].iloc[0]
        self.assertEqual(result.n_time_success, 5)
        self.assertEqual(result.n_token_success, 5)
        self.assertEqual(result.n_joint_success, 0)

    def test_missing_seed_or_metric_rejected_in_primary_analysis(self):
        data = self.data(1)
        with self.assertRaises(ValueError):
            CORE["joint_reference_analysis"](data.iloc[:-1])
        data.loc[len(data) - 1, "val_f1"] = np.nan
        with self.assertRaises(ValueError):
            CORE["joint_reference_analysis"](data)

    def test_pareto_uses_all_objectives_and_has_no_statistical_claim(self):
        values = [[10, 20, .001], [11, 21, .002], [12, 15, .003], [1, 1, .004]]
        self.assertEqual(CORE["non_dominated_mask"](values).tolist(), [False, True, True, True])


if __name__ == "__main__":
    unittest.main(verbosity=2)
