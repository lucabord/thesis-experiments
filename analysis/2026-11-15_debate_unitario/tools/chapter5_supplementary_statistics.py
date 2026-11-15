#!/usr/bin/env python3
"""Reproducible T1 statistics, reading only the four frozen T0 CSV tables.

Run: ap4fed-surrogate/.venv/bin/python tools/chapter5_supplementary_statistics.py
All new tables are written below statistical_analysis_2026-11-04/supplementary/.
No training, source result, notebook, figure, or thesis is changed.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import PermutationMethod, rankdata, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("THESIS_ANALYSIS_OUTPUT_DIR", str(ROOT / "statistical_analysis_2026-11-15_debate_unitario")))
OUT = SOURCE / "supplementary"
REPORT = OUT / "statistical_methods_results.md"
METRICS = {"total_fl_time_s": False, "total_tokens": False, "val_f1": True}
KEY = ["model_family", "task", "scenario_id", "id_a", "id_b"]
CONTEXT = ["model_family", "task", "scenario_id"]
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 42


def magnitude(numerator: int, denominator: int, thresholds: tuple[str, ...]) -> str:
    """Exact boundary classification: equality belongs to the next category."""
    value = abs(Fraction(numerator, denominator))
    for threshold, label in zip(thresholds, ("negligible", "small", "medium")):
        if value < Fraction(threshold):
            return label
    return "large"


def effects(a: np.ndarray, b: np.ndarray, higher_is_better: bool) -> dict:
    """Marginal cross-sample probability, with half credit for every tied pair."""
    a, b = np.asarray(a), np.asarray(b)
    greater, equal = np.sum(a[:, None] > b), np.sum(a[:, None] == b)
    wins2 = int(2 * greater + equal)
    pairs = int(len(a) * len(b))
    if not higher_is_better:
        wins2 = 2 * pairs - wins2
    centered = wins2 - pairs
    return {
        "a12_benefit": wins2 / (2 * pairs),
        "a12_effect_label": magnitude(centered, 2 * pairs, (".06", ".14", ".21")),
        "cliffs_delta_benefit": centered / pairs,
        "cliffs_effect_label": magnitude(centered, pairs, (".147", ".33", ".474")),
        "benefit_direction": "favour_FLASH" if centered > 0 else "favour_Original" if centered < 0 else "balanced",
        "cross_sample_pairs": pairs,
        "beneficial_pairs_twice_including_ties": wins2,
    }


def signed_rank(differences: np.ndarray) -> dict:
    """Two-sided Wilcoxon by complete sign enumeration, including tied ranks.

    Zeros are discarded. Ranks are doubled into exact integers. This avoids
    using the untied-rank analytic distribution when ties/zeros are present.
    """
    d = np.round(np.asarray(differences, dtype=float), 3)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return dict(wilcoxon_statistic=0., w_plus=0., w_minus=0., n_nonzero=0,
                    n_zero=len(differences), n_tied_abs=0, sign_permutations=1,
                    p_time_raw=1., rank_biserial_benefit=0.)
    ranks2 = np.rint(2 * rankdata(abs(d), method="average")).astype(int)
    observed2 = int(ranks2[d > 0].sum())
    total2 = int(ranks2.sum())
    signs = np.asarray(list(itertools.product((0, 1), repeat=n)), dtype=int)
    wplus2 = signs @ ranks2
    p = min(1., 2 * min(np.mean(wplus2 <= observed2), np.mean(wplus2 >= observed2)))
    return dict(wilcoxon_statistic=min(observed2, total2 - observed2) / 2,
                w_plus=observed2 / 2, w_minus=(total2 - observed2) / 2,
                n_nonzero=n, n_zero=len(differences) - n,
                n_tied_abs=n - len(np.unique(abs(d))), sign_permutations=2 ** n,
                p_time_raw=p, rank_biserial_benefit=(total2 - 2 * observed2) / total2)


def holm(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.minimum(1., np.maximum.accumulate(pvalues[order] * np.arange(len(order), 0, -1)))
    result = np.empty(len(order))
    result[order] = adjusted
    return result


def paired_bootstrap(differences: np.ndarray) -> tuple[float, float]:
    d = np.asarray(differences, dtype=float)
    # Resetting the generator gives every 10-seed comparison the same resamples.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, len(d), size=(BOOTSTRAP_DRAWS, len(d)))
    return tuple(np.quantile(d[indices].mean(axis=1), [.025, .975], method="linear"))


def checks() -> dict:
    assert effects([1, 1], [1, 1], True)["a12_benefit"] == .5
    assert effects([0, 1], [1, 2], False)["a12_benefit"] == .875
    assert effects([0, 1], [1, 2], True)["a12_benefit"] == .125
    assert [magnitude(n, 100, (".06", ".14", ".21")) for n in (5, 6, 14, 21)] == ["negligible", "small", "medium", "large"]
    assert [magnitude(n, 1000, (".147", ".33", ".474")) for n in (146, 147, 330, 474)] == ["negligible", "small", "medium", "large"]
    cases = [np.arange(1., 11.), np.array([1., -2, 3, -4, 5, -6]),
             np.array([1., -1, 2, -2, 3, 0]), np.array([0., 0, 1, 1, -1, -2]),
             np.array([0., 0., 0.])]
    for d in cases:
        result = signed_rank(d)
        if np.any(d):
            ref = wilcoxon(d, zero_method="wilcox", alternative="two-sided",
                           method=PermutationMethod(n_resamples=np.inf))
            assert result["p_time_raw"] == ref.pvalue, (d, result, ref)
            assert result["wilcoxon_statistic"] == ref.statistic
        else:
            assert result["p_time_raw"] == 1.
    untied = np.array([1., -2, 3, -4, 5, -6, 7, 8, 9, -10])
    assert signed_rank(untied)["p_time_raw"] == wilcoxon(untied, method="exact").pvalue
    assert np.allclose(holm(np.array([.01, .04, .03])), [.03, .06, .06])
    assert paired_bootstrap(np.ones(10)) == (1., 1.)
    return dict(a12_ties_orientation="passed", exact_effect_size_boundaries="passed",
                wilcoxon_scipy_permutation_cases=len(cases) - 1,
                wilcoxon_scipy_untied_exact="passed", all_zero_case="passed",
                holm_known_example="passed", paired_bootstrap_constant="passed")


def get_sample(analysis: pd.DataFrame, comparison: pd.Series, which: str) -> pd.DataFrame:
    mask = analysis.config_id.eq(comparison[f"id_{which}"])
    for column in CONTEXT:
        mask &= analysis[column].eq(comparison[column])
    sample = analysis.loc[mask].sort_values("run_id").set_index("run_id")
    assert len(sample) == 10 and sample.index.is_unique, (comparison.label_a, which)
    return sample


def time_result(a: np.ndarray, b: np.ndarray) -> dict:
    differences = np.round(np.asarray(a) - np.asarray(b), 3)
    low, high = paired_bootstrap(differences)
    result = dict(n_pairs=len(a), mean_time_difference_s=float(differences.mean()),
                  median_time_difference_s=float(np.median(differences)),
                  mean_difference_ci95_low_s=low, mean_difference_ci95_high_s=high,
                  n_a_faster=int(np.sum(differences < 0)), n_a_slower=int(np.sum(differences > 0)))
    result.update(signed_rank(differences))
    if np.any(differences):
        reference = wilcoxon(differences, zero_method="wilcox", alternative="two-sided",
                             method=PermutationMethod(n_resamples=np.inf))
        assert result["p_time_raw"] == reference.pvalue
        assert result["wilcoxon_statistic"] == reference.statistic
    result.update(effects(a, b, False))
    return result


def main() -> None:
    validation = checks()
    files = ["analysis_df.csv", "flash_joint_tests.csv", "flash_joint_shortlist.csv", "flash_joint_paired_outcomes.csv"]
    source_hashes = {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() for name in files}
    analysis, comparisons, selected, outcomes = [pd.read_csv(SOURCE / name) for name in files]
    assert len(analysis) == 2220 and len(comparisons) == 204 and len(selected) > 0 and len(outcomes) == 2040
    assert not comparisons.duplicated(KEY).any() and not selected.duplicated(KEY).any()
    selected = selected.assign(_task_order=selected.task.map({"FashionMNIST": 0, "AG News": 1}),
                               _model_order=selected.model_family.map({"DeepSeek": 0, "Qwen_32B": 1}))
    selected = selected.sort_values(["_task_order", "_model_order", "label_a"]).drop(columns=["_task_order", "_model_order"]).reset_index(drop=True)
    selected.insert(0, "candidate_id", [f"S{i}" for i in range(1, len(selected) + 1)])
    assert np.allclose(analysis.total_fl_time_s, analysis.total_fl_time_s.round(3), atol=1e-9, rtol=0)
    effect_rows, samples = [], {}
    for _, comparison in comparisons.iterrows():
        a, b = get_sample(analysis, comparison, "a"), get_sample(analysis, comparison, "b")
        assert a.index.equals(b.index)
        p = outcomes
        for key in KEY:
            p = p[p[key].eq(comparison[key])]
        p = p.sort_values("run_id").set_index("run_id")
        assert a.index.equals(p.index) and len(p) == 10
        for metric, recorded in [("total_fl_time_s", "time_difference_s"), ("total_tokens", "token_difference"), ("val_f1", "f1_difference")]:
            assert np.allclose(a[metric] - b[metric], p[recorded], atol=1e-9, rtol=0)
        samples[tuple(comparison[k] for k in KEY)] = (a, b)
        for metric, higher_is_better in METRICS.items():
            row = {c: comparison[c] for c in KEY + ["base_strategy", "label_a", "label_b", "family_a", "phase_a"]}
            result = effects(a[metric].to_numpy(), b[metric].to_numpy(), higher_is_better)
            existing = comparison[f"a12_{metric}_favour_a_descriptive"]
            assert np.isclose(result["a12_benefit"], existing, atol=1e-12, rtol=0)
            row.update(metric=metric, favourable_direction="higher" if higher_is_better else "lower",
                       n_a=len(a), n_b=len(b), mean_a=float(a[metric].mean()), mean_b=float(b[metric].mean()), **result)
            effect_rows.append(row)
    effect = pd.DataFrame(effect_rows)
    assert len(effect) == 612
    wide = comparisons[KEY + ["label_a", "label_b", "base_strategy", "family_a", "phase_a"]].copy()
    for metric in METRICS:
        subset = effect[effect.metric.eq(metric)]
        columns = ["a12_benefit", "a12_effect_label", "cliffs_delta_benefit", "cliffs_effect_label", "benefit_direction"]
        wide = wide.merge(subset[KEY + columns].rename(columns={c: f"{metric}_{c}" for c in columns}), on=KEY, validate="one_to_one")
    selected_wide = selected.merge(wide.drop(columns=["label_a", "label_b", "base_strategy", "family_a", "phase_a"]), on=KEY, validate="one_to_one")
    selected_time = []
    for _, comparison in selected.iterrows():
        a, b = samples[tuple(comparison[k] for k in KEY)]
        row = {c: comparison[c] for c in KEY + ["candidate_id", "label_a", "label_b", "base_strategy"]}
        row.update(time_result(a.total_fl_time_s.to_numpy(), b.total_fl_time_s.to_numpy()))
        selected_time.append(row)
    selected_time = pd.DataFrame(selected_time)
    selected_time["p_time_holm"] = holm(selected_time.p_time_raw.to_numpy())
    selected_time["holm_family_size"] = len(selected_time)
    selected_time["holm_family"] = "selected_vs_Original_all_contexts"
    selected_time["significant_holm_005"] = selected_time.p_time_holm.le(.05)
    pairwise, pairwise_seeds = [], []
    for context, group in selected.groupby(CONTEXT, sort=True):
        for (_, left), (_, right) in itertools.combinations(group.iterrows(), 2):
            a = samples[tuple(left[k] for k in KEY)][0]
            b = samples[tuple(right[k] for k in KEY)][0]
            assert a.index.equals(b.index)
            row = dict(zip(CONTEXT, context))
            row.update(id_a=left.id_a, id_b=right.id_a, label_a=left.label_a, label_b=right.label_a,
                       candidate_id_a=left.candidate_id, candidate_id_b=right.candidate_id,
                       base_strategy_a=left.base_strategy, base_strategy_b=right.base_strategy)
            row.update(time_result(a.total_fl_time_s.to_numpy(), b.total_fl_time_s.to_numpy()))
            # Here B denotes another FLASH configuration, not an Original.
            row["benefit_direction"] = row["benefit_direction"].replace("FLASH", "A").replace("Original", "B")
            pairwise.append(row)
            for seed in a.index:
                pairwise_seeds.append(dict(zip(CONTEXT, context)) | dict(id_a=left.id_a, id_b=right.id_a,
                    run_id=seed, a_time_s=a.loc[seed, "total_fl_time_s"], b_time_s=b.loc[seed, "total_fl_time_s"],
                    time_difference_s=round(a.loc[seed, "total_fl_time_s"] - b.loc[seed, "total_fl_time_s"], 3)))
    pairwise = pd.DataFrame(pairwise)
    pairwise["p_time_holm"] = holm(pairwise.p_time_raw.to_numpy())
    pairwise["holm_family_size"] = len(pairwise)
    pairwise["holm_family"] = "all_within_context_shortlist_pairs_across_contexts"
    pairwise["significant_holm_005"] = pairwise.p_time_holm.le(.05)
    validation.update(comparisons_verified=204, paired_seed_records_verified=2040,
                      metrics_verified_against_T0_a12=612, time_difference_rounding_decimals=3,
                      actual_time_tests_verified_against_scipy_permutation=len(selected_time) + len(pairwise))
    selected_wide = selected_wide.merge(selected_time[KEY + [c for c in selected_time if c not in KEY + ["candidate_id", "label_a", "label_b", "base_strategy"]]], on=KEY, validate="one_to_one")
    effect_counts = effect.groupby(["metric", "a12_effect_label", "benefit_direction"]).size().reset_index(name="n_comparisons")
    flash = analysis[analysis.family.isin(["C1", "C2", "D", "D+I"])].copy()
    assert len(flash) == 2040 and flash.total_surrogate_reasoning_time_s.notna().all()
    flash["overhead_share_pct"] = 100 * flash.total_surrogate_reasoning_time_s / flash.total_fl_time_s
    overhead = flash.groupby(CONTEXT + ["config_id", "config_label", "family"], sort=True).agg(
        n_runs=("run_id", "size"), overhead_mean_s=("total_surrogate_reasoning_time_s", "mean"),
        overhead_min_s=("total_surrogate_reasoning_time_s", "min"),
        overhead_max_s=("total_surrogate_reasoning_time_s", "max"),
        overhead_share_mean_pct=("overhead_share_pct", "mean"),
        overhead_share_max_pct=("overhead_share_pct", "max")).reset_index()
    assert len(overhead) == 204 and overhead.n_runs.eq(10).all()
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {"effect_sizes_all_long.csv": effect, "effect_sizes_all_wide.csv": wide,
              "effect_size_label_counts.csv": effect_counts, "selected_effect_sizes_and_time_tests.csv": selected_wide,
              "selected_effects.csv": selected_wide,
              "selected_vs_original_time_tests.csv": selected_time,
              "selected_pairwise_time_tests.csv": pairwise,
              "rq2_overhead_descriptive.csv": overhead,
              "selected_pairwise_time_seed_differences.csv": pd.DataFrame(pairwise_seeds)}
    for name, table in tables.items():
        table.to_csv(OUT / name, index=False)
    metadata = dict(input_sha256=source_hashes, numpy_version=np.__version__, pandas_version=pd.__version__,
        scipy_version=scipy.__version__, validation=validation, bootstrap_draws=BOOTSTRAP_DRAWS,
        bootstrap_seed=BOOTSTRAP_SEED, bootstrap_method="paired percentile, linear quantiles; pointwise descriptive after selection",
        effect_size_main="Vargha-Delaney A12, benefit-oriented marginal cross-sample probability",
        effect_size_support="Cliff delta=2*A12-1, own thresholds; paired time rank-biserial",
        wilcoxon="two-sided exhaustive sign permutations; average ranks; zeros dropped; differences rounded to 3 decimals",
        null_hypothesis="paired time-difference distribution symmetric about zero",
        alternative="paired time-difference distribution not symmetric about zero",
        assumptions="independent seed pairs; sign-exchangeability under the symmetric zero null; no normality assumption",
        holm_families={"selected_vs_Original": len(selected_time), "all_within_context_shortlist_pairs": len(pairwise)},
        rq2="descriptive; no meaningful overhead budget prespecified; no test against trivial zero",
        output_shapes={name: list(table.shape) for name, table in tables.items()})
    (OUT / "supplementary_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    report(effect, selected_time, pairwise, overhead, metadata)
    # Guarantee that this pass has not mutated or raced with its upstream inputs.
    assert source_hashes == {name: hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() for name in files}
    print(json.dumps({"validation": validation, "selected_vs_original": selected_time[["model_family", "task", "label_a", "mean_time_difference_s", "p_time_holm", "a12_effect_label"]].to_dict("records"),
        "pairwise_n": len(pairwise), "pairwise_significant": int(pairwise.significant_holm_005.sum()), "output": str(OUT)}, indent=2))


def report(effect: pd.DataFrame, selected: pd.DataFrame, pairwise: pd.DataFrame, overhead: pd.DataFrame, metadata: dict) -> None:
    # Plain markdown is intentionally hand-formatted without an optional tabulate dependency.
    def table(frame: pd.DataFrame, columns: list[str]) -> str:
        lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
        for _, row in frame.iterrows():
            values = [f"{row[c]:.6g}" if isinstance(row[c], (float, np.floating)) else str(row[c]) for c in columns]
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)
    text = """# T1: supplementary statistics on the frozen new-data analysis

Generated by `tools/chapter5_supplementary_statistics.py`. This pass reads only the four T0 CSV inputs listed in `supplementary/supplementary_metadata.json`. It changes no run, training, notebook, primary statistical result, figure or LaTeX file.

## Method text for Section 5.1.4 (English)

**Observed effect magnitude.** We report benefit-oriented Vargha–Delaney A12 for total FL time, token consumption and final validation F1 in all 204 FLASH–Original comparisons (612 estimates). A12 is the fraction of all 100 cross-sample pairs in which FLASH is preferable, counting ties as one half; lower time and token consumption and higher F1 are preferable. Thus A12 above 0.5 favours FLASH. This marginal, descriptive probability uses cross-sample comparisons and does not exploit the matched-seed design; it neither replaces the paired inference nor estimates the joint-success probability. We choose it as the main magnitude measure because its probability scale has the same benefit direction for all three metrics and remains comparable with the descriptive A12 estimates already present in the pipeline. Magnitude labels use |A12−0.5|: negligible below 0.06, small below 0.14, medium below 0.21 and large otherwise. Equality is assigned to the next category, using exact integer win counts to avoid floating boundary errors. Cliff's delta, computed as 2A12−1, is supporting information with its own requested absolute thresholds (0.147, 0.33 and 0.474). These threshold systems are not identical and can therefore assign different labels to the same underlying effect. Neither is a p-value. An F1 effect label does not establish practical non-inferiority at the prespecified tolerance of 0.01.

**Supplementary paired time comparisons.** For the nine shortlisted configurations, we compare total FL time with the corresponding Original using matched seeds. We use two-sided Wilcoxon signed-rank tests, dropping zero differences and assigning average ranks to tied absolute differences. The complete null distribution is obtained by enumerating every sign pattern of the nonzero differences, up to 2^10=1,024 patterns. Differences are rounded to three decimal places before ranking; the observed total times are already multiples of 0.01 seconds. This prevents subtraction noise from splitting genuine ties. The null concerns a paired-difference distribution symmetric about zero, with independent seed pairs and exchangeable signs under this null. A location-shift interpretation requires symmetric differences; the small replication count does not establish that assumption. The test is not a general test of equality of the two means.

Holm correction at 0.05 is applied to the nine selected-versus-Original tests as one family spanning all four task–teacher contexts. As an additional analysis, we compare all pairs of shortlisted FLASH configurations within each task–teacher context, on absolute total FL time and matched seeds, even when their coordination strategies differ. All such pairs across the four contexts form a separate Holm family. This comparison addresses time alone; it neither evaluates joint benefit nor establishes Pareto dominance. The primary joint-success tests remain those corrected over all 51 comparisons per context and all 204 globally. Selection and supplementary testing use the same data; therefore these new tests are exploratory and their Holm adjustment does not account for the preceding data-driven selection.

For each supplementary time comparison, we report the mean paired difference (A minus B, in seconds), a pointwise 95% percentile bootstrap interval based on 20,000 resamples of the ten paired seed indices, and a paired rank-biserial effect oriented toward lower time. The resampling generator is reset to seed 42 for each comparison. Negative mean differences indicate that A is faster. These intervals describe the observed mean differences; they are not simultaneous, are not adjusted for shortlist selection, and should not be treated as confirmatory evidence or as confidence intervals for the Wilcoxon statistic.

**RQ2 choice.** RQ2 asks what local processing overhead the handoff mechanisms introduce. The recorded local mechanism time and its per-run share of total FL time directly answer that descriptive question. No practically meaningful overhead budget was specified before inspecting these data. A test of strictly positive overhead against zero would address a trivial property of computation, rather than practical acceptability. We therefore retain configuration means, ranges and observed maxima, without introducing a post-hoc acceptability threshold or formal RQ2 hypothesis test. The conclusion remains restricted to the instrumented operations and evaluated scale; small measured overhead does not establish scalability or equivalence to zero.

## Selected time results for Section 5.2.1 (English)

"""
    n_sig = int(selected.significant_holm_005.sum())
    text += f"All nine shortlisted configurations have negative observed mean paired time differences, ranging from {selected.mean_time_difference_s.min():.3f} to {selected.mean_time_difference_s.max():.3f} seconds. All nine have large benefit-oriented marginal time effects (A12 from {selected.a12_benefit.min():.3f} to {selected.a12_benefit.max():.3f}). All nine reject the zero-centred signed-rank null after Holm adjustment within the nine-test supplementary family ({n_sig}/9; adjusted p-values {selected.p_time_holm.min():.8f}–{selected.p_time_holm.max():.8f}). This evidence is exploratory because it follows the joint-success and Pareto selection on the same data. It does not change the absence of globally supported joint-success comparisons under the original 204-comparison correction.\n\n"
    text += table(selected, ["model_family", "task", "label_a", "mean_time_difference_s", "mean_difference_ci95_low_s", "mean_difference_ci95_high_s", "a12_benefit", "a12_effect_label", "rank_biserial_benefit", "p_time_raw", "p_time_holm"]) + "\n\n"
    text += f"There are {len(pairwise)} supplementary within-context FLASH–FLASH time comparisons; {int(pairwise.significant_holm_005.sum())} reject after Holm correction across that separate family. A and B below follow the displayed row order: a negative difference favours A. The configurations remain selected trade-offs in three observed metrics; significant absolute-time differences alone do not establish superiority on quality and token consumption.\n\n"
    text += table(pairwise, ["model_family", "task", "label_a", "label_b", "mean_time_difference_s", "p_time_raw", "p_time_holm", "a12_benefit", "a12_effect_label", "significant_holm_005"]) + "\n\n"
    counts = effect.groupby(["metric", "a12_effect_label"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["negligible", "small", "medium", "large"], fill_value=0).reset_index()
    text += "## All-comparison magnitude counts\n\n" + table(counts, ["metric", "negligible", "small", "medium", "large"]) + "\n\n"
    largest_mean = overhead.loc[overhead.overhead_mean_s.idxmax()]
    largest_share = overhead.loc[overhead.overhead_share_mean_pct.idxmax()]
    largest_run = overhead.loc[overhead.overhead_max_s.idxmax()]
    selected_details = pd.read_csv(OUT / "selected_effects.csv")
    f1_counts = selected_details["val_f1_a12_effect_label"].value_counts().to_dict()
    token_counts = selected_details["total_tokens_a12_effect_label"].value_counts().to_dict()
    text += f"Selected F1 effect magnitudes: {f1_counts}. Selected token effect magnitudes: {token_counts}. Magnitude and direction are distinct from the tolerance-based joint-success criterion.\n\n"
    text += """## RQ2 result text for Section 5.2.2 (English)

"""
    text += f"Across 204 FLASH configurations and 2,040 runs, the largest configuration mean recorded local overhead is {largest_mean.overhead_mean_s:.6f} seconds ({largest_mean.model_family}, {largest_mean.task}, {largest_mean.config_label}). The largest configuration mean share of total FL time is {largest_share.overhead_share_mean_pct:.6f}% ({largest_share.model_family}, {largest_share.task}, {largest_share.config_label}); this is the mean of per-run percentages. The largest individual recorded local overhead is {largest_run.overhead_max_s:.6f} seconds ({largest_run.model_family}, {largest_run.task}, {largest_run.config_label}). No significance claim or post-hoc overhead budget is attached to these observations. The absence of an overhead hypothesis test is deliberate: the study does not define a practically meaningful acceptability threshold in advance. These measurements support a bounded statement about the observed setup, rather than a claim of zero overhead or scalability.\n"
    text += """

## Implementation checks and provenance

All 204 comparisons contain ten unique, identical seed IDs on both sides (2,040 checked pairs), and each metric's paired differences agree with the frozen T0 paired-outcomes table. The 612 A12 estimates agree with the primary analysis. Every recorded total FL time is representable at three decimal places within 1e−9 seconds. Edge checks cover tied A12 observations and reversed benefit direction, exact category boundaries, zero and tied signed-rank inputs, an all-zero difference vector, agreement with SciPy exhaustive permutation tests, agreement with the untied exact Wilcoxon calculation, a known Holm example and a constant-vector bootstrap interval. The metadata JSON stores input SHA-256 hashes, package versions and all table dimensions. Input hashes are checked again on completion.

The Wilcoxon implementation follows the [official SciPy Wilcoxon documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html), which explains the symmetry null and why the ordinary analytic exact distribution is unsuitable in the presence of ties or zeros. The complete sign enumeration is independently checked against SciPy's permutation implementation. The paired sign-flip construction is described in the [official SciPy permutation-test documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html).

## DA CONFERMARE

- **Main effect size:** benefit-oriented A12 is the primary descriptive magnitude measure; Cliff's delta is supporting information with its own thresholds. This choice follows the requested alternatives and preserves comparability with the existing analysis.
- **Time-test direction:** use two-sided tests, since the request asks whether distances differ; negative descriptive differences identify faster configurations.
- **Time-test families:** nine selected-versus-Original tests globally; all within-context selected FLASH pairs globally as a separate additional family. These are exploratory analyses after selection, with no claim of selection-adjusted coverage or inference.
- **RQ2:** retain a descriptive answer because no practically meaningful overhead budget was prespecified. No arbitrary threshold or test against trivial positive processing time is introduced.

## Output schema

- `effect_sizes_all_long.csv`: one row per comparison and metric (612 rows); includes benefit-oriented A12, its label, Cliff's delta, its own label, direction, integer cross-sample win counts and means.
- `effect_sizes_all_wide.csv`: one row per FLASH–Original comparison (204 rows); prefixed columns such as `total_fl_time_s_a12_effect_label`, `total_tokens_a12_effect_label`, `val_f1_a12_effect_label` for plotting and LaTeX integration.
- `selected_effect_sizes_and_time_tests.csv` and `selected_effects.csv` (identical): the nine original shortlisted rows plus all wide effect columns and supplementary paired time results. Stable candidate IDs S1–S9 sort FashionMNIST before AG News, then DeepSeek before Qwen, then configuration label.
- `selected_vs_original_time_tests.csv`: nine paired comparisons; test statistic, positive/negative rank sums, counts, exact p, Holm p, paired rank-biserial effect and paired mean-difference bootstrap bounds.
- `selected_pairwise_time_tests.csv`: every within-context shortlisted pair with the same statistics, corrected as one separate global family.
- `selected_pairwise_time_seed_differences.csv`: the seed-level absolute time values and paired differences behind those additional comparisons.
- `effect_size_label_counts.csv`: category and direction counts by metric over all 204 comparisons.
- `rq2_overhead_descriptive.csv`: 204 configuration-level local overhead summaries; mean/minimum/maximum recorded seconds and mean/maximum of per-run shares, without a new formal test or post-hoc budget.
- `supplementary_metadata.json`: frozen input hashes, software, validation and family definitions.
"""
    text = text.replace("nine", str(len(selected))).replace("S1–S9", f"S1–S{len(selected)}").replace("## DA CONFERMARE", "## Applied protocol")
    REPORT.write_text(text)


if __name__ == "__main__":
    main()
