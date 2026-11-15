"""RQ2: exploratory run-level uncertainty estimates, without an overhead budget test.

The module is embedded verbatim in the final notebook; no project import is
required there. Each configuration remains a separate estimand. Its ten full
runs are resampled together for time and denominator, never individual rounds.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tesi-rq2-matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "tesi-rq2-cache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import scipy
from scipy import stats

RQ2_GROUPS = ["task", "model_family", "scenario_id", "family", "config_id", "config_label"]
RQ2_METRICS = ["local_time_s", "local_share_pct"]
RQ2_RESAMPLES = 20_000
RQ2_SEED = 42
RQ2_FAMILIES = ["C1", "C2", "D", "D+I"]


def rq2_statistic(local_time, fl_time, axis=-1):
    return np.stack((np.mean(local_time, axis=axis),
                     np.mean(100.0 * local_time / fl_time, axis=axis)))


def rq2_bootstrap(local_time, fl_time):
    """Joint run resampling; two estimands, with BCa and percentile endpoints."""
    local_time, fl_time = np.asarray(local_time, float), np.asarray(fl_time, float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = stats.bootstrap(
            (local_time, fl_time), rq2_statistic, paired=True, vectorized=True,
            n_resamples=RQ2_RESAMPLES, confidence_level=.95, method="BCa",
            rng=np.random.default_rng(RQ2_SEED), batch=RQ2_RESAMPLES,
        )
    observed = rq2_statistic(local_time, fl_time)
    distribution = result.bootstrap_distribution
    percentile = np.quantile(distribution, [.025, .975], axis=1, method="linear")
    # Independently reconstruct BCa: midrank bias correction and paired jackknife.
    n = len(local_time)
    jackknife = np.stack([
        rq2_statistic(np.delete(local_time, i), np.delete(fl_time, i))
        for i in range(n)
    ], axis=1)
    influences = jackknife.mean(axis=1, keepdims=True) - jackknife
    acceleration = np.sum(influences ** 3, axis=1) / (
        6 * np.sum(influences ** 2, axis=1) ** 1.5)
    bias_fraction = ((distribution < observed[:, None]).sum(axis=1)
                     + (distribution <= observed[:, None]).sum(axis=1)) / (2 * RQ2_RESAMPLES)
    z0 = stats.norm.ppf(bias_fraction)
    z_alpha = stats.norm.ppf([.025, .975])
    adjusted_quantiles = stats.norm.cdf(
        z0[:, None] + (z0[:, None] + z_alpha) /
        (1 - acceleration[:, None] * (z0[:, None] + z_alpha)))
    independent = np.stack([
        np.quantile(distribution[j], adjusted_quantiles[j], method="linear")
        for j in range(2)
    ])
    endpoints = np.column_stack((result.confidence_interval.low,
                                 result.confidence_interval.high))
    if not np.isfinite(endpoints).all():
        raise ValueError("Non-finite BCa interval; inspect the configuration, do not silently switch methods.")
    np.testing.assert_allclose(endpoints, independent, rtol=1e-10, atol=1e-12)
    return dict(observed=observed, bca=endpoints, percentile=percentile.T,
                standard_error=result.standard_error, acceleration=acceleration,
                bias_z0=z0, jackknife=jackknife,
                warnings=[f"{x.category.__name__}: {x.message}" for x in caught])


def rq2_validate_method(local_time, fl_time):
    """Determinism, unit scaling and preservation of the time/share association."""
    first = rq2_bootstrap(local_time, fl_time)
    repeat = rq2_bootstrap(local_time, fl_time)
    scaled = rq2_bootstrap(1000 * local_time, 1000 * fl_time)
    np.testing.assert_array_equal(first["bca"], repeat["bca"])
    np.testing.assert_allclose(scaled["bca"][0], 1000 * first["bca"][0], rtol=1e-10)
    np.testing.assert_allclose(scaled["bca"][1], first["bca"][1], rtol=1e-10)
    np.testing.assert_allclose(first["observed"][1], np.mean(100 * local_time / fl_time))
    # A constant denominator makes the two estimands exact linear transforms.
    # Exact integer inputs avoid changing numerical tie classification in BCa's
    # bias correction through floating-point multiplication/division.
    synthetic_local = np.array([1., 2., 3., 4., 5., 6., 7., 8., 9., 20.])
    constant = rq2_bootstrap(synthetic_local, np.full(10, 100.))
    np.testing.assert_array_equal(constant["bca"][1], constant["bca"][0])
    return {"deterministic_seed": True, "unit_scaling": True,
            "mean_of_per_run_shares": True, "paired_resampling": True,
            "independent_bca_formula": True}


def rq2_make_figures(intervals, destination):
    """Eight independent panels and a shared legend for two four-panel figures."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    palette = {"Voting": "#3575a8", "Role": "#c47930", "Debate": "#428769"}
    markers = {"Voting": "o", "Role": "s", "Debate": "^"}
    files, positions = [], []

    def save(fig, stem):
        for extension in ["pdf", "svg", "png"]:
            target = destination / f"{stem}.{extension}"
            kwargs = {"metadata": {"CreationDate": None, "ModDate": None}} if extension == "pdf" else {}
            fig.savefig(target, dpi=220, bbox_inches="tight", pad_inches=.04, **kwargs)
            files.append(target.name)
        plt.close(fig)

    for task, slug in [("FashionMNIST", "fashionmnist"), ("AG News", "ag_news")]:
        with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5,
                             "axes.labelsize": 10.5, "xtick.labelsize": 9.5,
                             "ytick.labelsize": 9.5, "axes.labelcolor": "black",
                             "xtick.color": "black", "ytick.color": "black",
                             "axes.edgecolor": ".15", "axes.linewidth": .7,
                             "xtick.major.width": .7, "ytick.major.width": .7,
                             "figure.facecolor": "white", "axes.facecolor": "white",
                             "axes.spines.top": False, "axes.spines.right": False,
                             "pdf.fonttype": 42, "svg.fonttype": "none"}):
            for teacher, teacher_slug in [("DeepSeek", "deepseek"), ("Qwen_32B", "qwen")]:
                group = intervals[(intervals.task == task) & (intervals.model_family == teacher)]
                order = group[group.metric == "local_time_s"].copy()
                order["_family"] = order.family.map(dict(zip(RQ2_FAMILIES, range(4))))
                order = order.sort_values(["_family", "base_strategy", "gate_value", "config_id"])
                config_order = order.config_id.tolist()
                centres, boundaries = [], []
                cursor = 0
                for family in RQ2_FAMILIES:
                    count = int(order.family.eq(family).sum())
                    centres.append(cursor + (count - 1) / 2)
                    cursor += count
                    boundaries.append(cursor - .5)
                for row_index, metric in enumerate(RQ2_METRICS):
                    fig, ax = plt.subplots(figsize=(5.6, 3.15))
                    values = group[group.metric == metric].set_index("config_id").loc[config_order]
                    scale = 1000 if metric == "local_time_s" else 1
                    for x, (_, point) in enumerate(values.iterrows()):
                        colour = palette[point.base_strategy]
                        lo, hi, mean = scale * np.array([point.bca_low, point.bca_high, point["mean"]])
                        ax.plot([x, x], [lo, hi], color=colour, lw=1.1, alpha=.85)
                        ax.scatter(x, mean, color=colour, marker=markers[point.base_strategy],
                                   s=17, zorder=3, linewidths=.35, edgecolors="white")
                        if row_index == 0:
                            positions.append(dict(task=task, model_family=teacher,
                                                  position=x, config_id=point.name,
                                                  config_label=point.config_label))
                    for boundary in boundaries[:-1]:
                        ax.axvline(boundary, color=".82", lw=.6)
                    ax.set_xticks(centres, RQ2_FAMILIES)
                    ax.set_xlim(-1, len(config_order))
                    # Identical metric axes across teachers within each task.
                    upper = intervals.loc[(intervals.task == task) &
                                          (intervals.metric == metric), "bca_high"].max()
                    ax.set_ylim(0, upper * scale * 1.06)
                    ax.grid(axis="y", alpha=.25)
                    ax.grid(axis="x", visible=False)
                    ax.set_ylabel("Recorded local time (ms/run)" if metric == "local_time_s"
                                  else "Mean share of FL time (%)")
                    # Fixed margins preserve identical plotting areas in all panels.
                    fig.subplots_adjust(left=.18, right=.985, bottom=.14, top=.97)
                    metric_slug = "time" if metric == "local_time_s" else "share"
                    save(fig, f"rq2_overhead_{slug}_{teacher_slug}_{metric_slug}")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig = plt.figure(figsize=(5.6, .38))
        handles = [Line2D([], [], color=c, marker=markers[s], linestyle="none",
                          markersize=5, label=s) for s, c in palette.items()]
        fig.legend(handles=handles, loc="center", ncol=3, frameon=False,
                   fontsize=11, handlelength=1, columnspacing=2)
        save(fig, "rq2_overhead_shared_legend")
    pd.DataFrame(positions).to_csv(destination / "configuration_positions.csv", index=False)
    return files


def rq2_run_analysis(data, output_directory, make_figures=True):
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    selected = data[data.family.isin(RQ2_FAMILIES)].copy()
    required = RQ2_GROUPS + ["run_id", "base_strategy", "total_surrogate_reasoning_time_s",
                             "total_fl_time_s", "adaptive_decisions", "cache_threshold", "uncertainty_width"]
    missing = set(required) - set(selected)
    if missing:
        raise ValueError(f"Missing RQ2 fields: {sorted(missing)}")
    selected = selected[required].sort_values(RQ2_GROUPS + ["run_id"]).reset_index(drop=True)
    assert len(selected) == 2040
    assert not selected.duplicated(RQ2_GROUPS + ["run_id"]).any()
    assert selected.adaptive_decisions.eq(9).all()
    for column in ["total_surrogate_reasoning_time_s", "total_fl_time_s"]:
        assert np.isfinite(selected[column]).all() and selected[column].gt(0).all()
    selected["local_time_s"] = selected.total_surrogate_reasoning_time_s
    selected["local_share_pct"] = 100 * selected.local_time_s / selected.total_fl_time_s
    selected.to_csv(output_directory / "rq2_run_observations.csv", index=False)
    rows, recorded_warnings, method_checks = [], [], None
    for key, group in selected.groupby(RQ2_GROUPS, sort=True, dropna=False):
        group = group.sort_values("run_id")
        assert len(group) == 10 and set(group.run_id) == {f"run_{i:02d}" for i in range(1, 11)}
        assert group.base_strategy.nunique() == 1
        local_time, fl_time = group.local_time_s.to_numpy(), group.total_fl_time_s.to_numpy()
        result = rq2_bootstrap(local_time, fl_time)
        if method_checks is None:
            method_checks = rq2_validate_method(local_time, fl_time)
        common = dict(zip(RQ2_GROUPS, key))
        common.update(n_runs=10, base_strategy=group.base_strategy.iloc[0],
                      gate_value=float(group.cache_threshold.iloc[0] if group.family.iloc[0] in {"C1", "C2"}
                                       else group.uncertainty_width.iloc[0]))
        for metric_index, metric in enumerate(RQ2_METRICS):
            values = group[metric].to_numpy()
            lo, hi = result["bca"][metric_index]
            plo, phi = result["percentile"][metric_index]
            mean = float(values.mean())
            np.testing.assert_allclose(result["observed"][metric_index], mean)
            assert values.min() - 1e-12 <= lo <= hi <= values.max() + 1e-12
            rows.append(dict(**common, metric=metric, mean=mean,
                             median=float(np.median(values)), std=float(np.std(values, ddof=1)),
                             q25=float(np.quantile(values, .25)), q75=float(np.quantile(values, .75)),
                             minimum=float(values.min()), maximum=float(values.max()),
                             bca_low=float(lo), bca_high=float(hi),
                             percentile_low=float(plo), percentile_high=float(phi),
                             bootstrap_standard_error=float(result["standard_error"][metric_index]),
                             bca_acceleration=float(result["acceleration"][metric_index]),
                             bca_bias_z0=float(result["bias_z0"][metric_index]),
                             bca_width=float(hi-lo), percentile_width=float(phi-plo),
                             max_endpoint_difference=float(max(abs(lo-plo), abs(hi-phi))),
                             mean_inside_bca=bool(lo <= mean <= hi),
                             max_jackknife_relative_mean_change=float(
                                 np.max(abs(result["jackknife"][metric_index] - mean)) / mean)))
        recorded_warnings.extend([dict(**common, warning=w) for w in result["warnings"]])
    intervals = pd.DataFrame(rows)
    assert len(intervals) == 408
    assert intervals.groupby(["task", "model_family", "metric"]).size().eq(51).all()
    intervals.to_csv(output_directory / "rq2_configuration_intervals.csv", index=False)
    # Summaries are ranges across configuration-specific estimates, never pooled CIs.
    summary = intervals.groupby(["task", "family", "metric"], sort=True).agg(
        configurations=("config_id", "size"), mean_min=("mean", "min"), mean_max=("mean", "max"),
        median_ci_width=("bca_width", "median"), max_ci_width=("bca_width", "max"),
        median_relative_ci_width=("bca_width", lambda x: np.nan),
        largest_observation=("maximum", "max"),
        median_method_endpoint_difference=("max_endpoint_difference", "median"),
        max_method_endpoint_difference=("max_endpoint_difference", "max")).reset_index()
    relative = intervals.assign(relative_ci_width=intervals.bca_width / intervals["mean"])
    rel = relative.groupby(["task", "family", "metric"]).relative_ci_width.median()
    summary["median_relative_ci_width"] = [float(rel.loc[(r.task, r.family, r.metric)])
                                           for r in summary.itertuples()]
    summary.to_csv(output_directory / "rq2_uncertainty_summary.csv", index=False)
    figures = rq2_make_figures(intervals, output_directory / "figures") if make_figures else []
    metadata = dict(
        protocol="rq2_run_bootstrap_bca_v1", analysis_role="exploratory_estimation",
        runs=len(selected), configurations=204, intervals=len(intervals),
        metrics=RQ2_METRICS, resamples=RQ2_RESAMPLES, random_seed=RQ2_SEED,
        confidence_level=.95, primary_method="BCa", sensitivity_method="percentile",
        sampling_unit="complete run within each configuration; paired local and FL time",
        share_estimand="mean of the ten per-run percentages; not ratio of means",
        coverage="pointwise; not simultaneous; not adjusted for selection",
        hypothesis_test=None, overhead_acceptability_budget=None,
        numpy_version=np.__version__, pandas_version=pd.__version__, scipy_version=scipy.__version__,
        observations_sha256=hashlib.sha256((output_directory / "rq2_run_observations.csv").read_bytes()).hexdigest(),
        validation=dict(**method_checks, independent_bca_intervals_verified=408,
                        finite_ordered_intervals=True, complete_unique_seeds=True,
                        warning_count=len(recorded_warnings)),
        warnings=recorded_warnings, figures=figures,
        limitations=["Ten runs per configuration; bootstrap cannot recover unseen rare events.",
                     "Inference is conditional on the observed scenario and experimental process.",
                     "Caching and distillation timing boundaries differ; no mechanism ranking.",
                     "Observed maxima are not upper confidence or prediction bounds.",
                     "Per-decision estimates divide run-level results by nine; not extra replications."])
    (output_directory / "rq2_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    report_lines = ["# RQ2 — exploratory uncertainty estimates", "",
                    "204 configurations, 10 complete runs each; 408 pointwise 95% BCa intervals.",
                    "Percentile intervals use the same 20,000 bootstrap resamples (seed 42).",
                    "No hypothesis test against zero or post-hoc acceptability budget is introduced.", "",
                    "## Largest observed configuration means (selected descriptively)", ""]
    for metric in RQ2_METRICS:
        row = intervals[intervals.metric == metric].sort_values("mean").iloc[-1]
        report_lines.append(f"- {metric}: {row.model_family}, {row.task}, {row.config_label}: "
                            f"mean {row['mean']:.9f}; BCa [{row.bca_low:.9f}, {row.bca_high:.9f}]; "
                            f"percentile [{row.percentile_low:.9f}, {row.percentile_high:.9f}].")
    markdown_table = ["| " + " | ".join(summary.columns) + " |",
                      "| " + " | ".join("---" for _ in summary.columns) + " |"]
    for values in summary.itertuples(index=False, name=None):
        markdown_table.append("| " + " | ".join(
            f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in values) + " |")
    report_lines += ["", "These examples are selected on their observed means. Their intervals "
                      "are individual intervals, not bounds for the maximum across all configurations.",
                    "", "## Complete summary", "", "\n".join(markdown_table),
                    "", "## Interpretation", "",
                    "The intervals estimate configuration-specific mean recorded processing and mean "
                    "per-run share. They do not test acceptability, equivalence or scalability. "
                    "Timing boundaries differ between families. Ten runs limit bootstrap accuracy; "
                    "percentile sensitivity is reported for every interval, without choosing a method "
                    "according to its result."]
    (output_directory / "rq2_results.md").write_text("\n".join(report_lines) + "\n")
    return dict(intervals=intervals, summary=summary, observations=selected, metadata=metadata)


# CLI_ENTRY — excluded when embedding this module into the notebook.
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = rq2_run_analysis(pd.read_csv(args.input), args.output)
    print(json.dumps(results["metadata"], indent=2))
