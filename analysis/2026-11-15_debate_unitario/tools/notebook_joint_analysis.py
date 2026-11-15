"""Protocollo principale: beneficio congiunto nelle coppie di run, senza nuovi esperimenti."""


def non_dominated_mask(values):
    """Frontiera descrittiva: tutte le colonne hanno verso favorevole crescente."""
    values = np.asarray(values, dtype=float)
    return np.asarray([
        not np.any(np.all(values >= value, axis=1) & np.any(values > value, axis=1))
        for value in values
    ], dtype=bool)


def joint_reference_analysis(data, expected_pairs=10):
    """H0: P(F1 loss <= .01 AND lower FL time AND fewer tokens) <= .5.

    Correzione principale entro teacher/task/scenario; controllo globale su
    tutte le configurazioni valutate. Nessun filtro prima di Holm.
    Le medie, A12 e le frontiere restano descrittivi.
    """
    metrics = ["val_f1", "total_fl_time_s", "total_tokens"]
    runs = data[data["phase"].isin(["Original", "Cache", "Distillation"])].copy()
    group_cols = ["model_family", "task", "scenario_id", "base_strategy"]
    rows, outcomes = [], []
    for key, group in _group_items(runs, group_cols):
        context = _context(key, group_cols)
        original = group[group["phase"].eq("Original")]
        if original["config_id"].nunique() != 1:
            raise ValueError("Baseline Original assente o ambigua nel contesto: " + str(context))
        for config_id, sample in group[group["phase"].isin(["Cache", "Distillation"])].groupby("config_id"):
            paired = align_run_pairs(sample, original, metrics, require_complete=True)
            n = len(paired)
            if n != expected_pairs:
                raise ValueError(f"Attese {expected_pairs} coppie, trovate {n} per {config_id} / {context}")
            x = np.column_stack([paired[f"{m}_a"].to_numpy(float) for m in metrics])
            y = np.column_stack([paired[f"{m}_b"].to_numpy(float) for m in metrics])
            if (y[:, 1:] <= 0).any():
                raise ValueError("Baseline con costo non positivo: risparmio percentuale non definito.")
            quality_units = np.rint(x[:, 0] * 10000).astype(np.int64) - np.rint(y[:, 0] * 10000).astype(np.int64)
            f1_delta = quality_units / 10000
            time_delta = paired_difference(x[:, 1], y[:, 1], "total_fl_time_s")
            token_delta = paired_difference(x[:, 2], y[:, 2], "total_tokens")
            quality = quality_units >= -int(round(F1_MARGIN * 10000))
            time = time_delta < 0
            tokens = token_delta < 0
            joint = quality & time & tokens
            k = int(joint.sum())
            descriptor = sample.iloc[0]
            identity = {
                **context, "id_a": config_id, "id_b": original["config_id"].iloc[0],
                "label_a": descriptor["config_label"], "label_b": original["config_label"].iloc[0],
                "family_a": descriptor["family"], "phase_a": descriptor["phase"],
            }
            row = {
                **identity, "n_pairs": n, "n_joint_success": k,
                "n_quality_success": int(quality.sum()), "n_time_success": int(time.sum()),
                "n_token_success": int(tokens.sum()), "success_fraction": k / n,
                "p_joint_raw": exact_success_pvalue(k, n),
                "test": "exact_paired_joint_binomial", "analysis_role": "primary_exploratory",
                "mean_f1": float(x[:, 0].mean()), "mean_reference_f1": float(y[:, 0].mean()),
                "mean_f1_difference": float(f1_delta.mean()), "median_f1_difference": float(np.median(f1_delta)),
                "worst_f1_difference": float(f1_delta.min()),
                "mean_fl_time_s": float(x[:, 1].mean()), "mean_reference_fl_time_s": float(y[:, 1].mean()),
                "mean_tokens": float(x[:, 2].mean()), "mean_reference_tokens": float(y[:, 2].mean()),
                "time_saving_pct": float(100 * (1 - x[:, 1].mean() / y[:, 1].mean())),
                "token_saving_pct": float(100 * (1 - x[:, 2].mean() / y[:, 2].mean())),
                "handoff_pct": float(100 * sample["handoff_rate"].mean()),
                "overhead_mean_s": float(sample["total_surrogate_reasoning_time_s"].mean()),
                "cache_threshold": descriptor["cache_threshold"],
                "uncertainty_width": descriptor["uncertainty_width"],
            }
            for column, metric in enumerate(metrics):
                cross = paired_difference(x[:, column, None], y[None, :, column], metric)
                effect = float(np.mean((cross > 0) + .5 * (cross == 0)))
                row[f"a12_{metric}_favour_a_descriptive"] = effect if metric == "val_f1" else 1 - effect
            rows.append(row)
            for i, seed in enumerate(paired["run_id"]):
                outcomes.append({
                    **identity, "run_id": seed, "f1_difference": float(f1_delta[i]),
                    "time_difference_s": float(time_delta[i]), "token_difference": float(token_delta[i]),
                    "quality_success": bool(quality[i]), "time_success": bool(time[i]),
                    "tokens_success": bool(tokens[i]), "joint_success": bool(joint[i]),
                })
    tests = pd.DataFrame(rows)
    if tests.empty:
        raise ValueError("Nessun confronto FLASH contro Original disponibile.")
    tests["p_joint_holm_context"] = np.nan
    tests["context_family_size"] = 0
    tests["success_lower_context_bonferroni"] = np.nan
    tests["on_cost_frontier_eligible"] = False
    tests["on_quality_time_frontier_eligible"] = False
    tests["on_three_objective_frontier_eligible"] = False
    families = ["model_family", "task", "scenario_id"]
    for _, family in tests.groupby(families, dropna=False):
        index, m = family.index, len(family)
        tests.loc[index, "p_joint_holm_context"] = multipletests(family["p_joint_raw"], method="holm")[1]
        tests.loc[index, "context_family_size"] = m
        tests.loc[index, "success_lower_context_bonferroni"] = [
            0.0 if k == 0 else float(stats.beta.ppf(ALPHA / m, k, n - k + 1))
            for k, n in zip(family["n_joint_success"], family["n_pairs"])
        ]
    tests["p_joint_holm_global"] = multipletests(tests["p_joint_raw"], method="holm")[1]
    tests["supported_in_context"] = tests["p_joint_holm_context"].le(ALPHA)
    tests["supported_globally"] = tests["p_joint_holm_global"].le(ALPHA)
    for _, family in tests.groupby(families, dropna=False):
        eligible = family[family["supported_in_context"]]
        for columns, flag in [
            (["time_saving_pct", "token_saving_pct"], "on_cost_frontier_eligible"),
            (["time_saving_pct", "mean_f1_difference"], "on_quality_time_frontier_eligible"),
            (["time_saving_pct", "token_saving_pct", "mean_f1_difference"], "on_three_objective_frontier_eligible"),
        ]:
            if len(eligible):
                tests.loc[eligible.index, flag] = non_dominated_mask(eligible[columns].to_numpy(float))
    summary = tests.groupby(families, as_index=False).agg(
        comparisons=("id_a", "size"), supported_context=("supported_in_context", "sum"),
        supported_global=("supported_globally", "sum"),
        on_three_objective_frontier=("on_three_objective_frontier_eligible", "sum"),
        on_quality_time_frontier=("on_quality_time_frontier_eligible", "sum"),
        on_cost_frontier=("on_cost_frontier_eligible", "sum"),
        smallest_context_p=("p_joint_holm_context", "min"),
        smallest_global_p=("p_joint_holm_global", "min"),
    )
    shortlist = tests[tests["on_three_objective_frontier_eligible"]].copy()
    return {"tests": tests, "paired_outcomes": pd.DataFrame(outcomes), "summary": summary, "shortlist": shortlist}
