"""Analisi identica per ogni teacher, con input live già preparato dal core."""


def _model_prefix(model, section):
    return "".join(c if c.isalnum() else "_" for c in str(model)).lower() + "_" + section


def _model_runs(model, data, phases):
    return data.loc[
        data["model_family"].eq(model) & data["phase"].isin(phases)
    ].copy()


def _model_tables(tables, prefix):
    for name, table in tables.items():
        if isinstance(table, pd.DataFrame):
            show_table(table, prefix + "_" + name)


def _model_plots_reference(tests, title, prefix):
    if tests.empty:
        return
    # Una figura per famiglia/blocco, non una sola figura con tutte le tecniche.
    for (family, block), panel in tests.groupby(["family_a", "block_a"], dropna=False):
        tag = _model_prefix(str(family) + "_" + str(block), "reference")
        plot_differences(
            panel,
            f"{title} · {family} · {block}: configurazione − Original",
            prefix + "_" + tag,
            metrics=METRICS,
            row="base_strategy",
        )


def _model_matched_families(data, family_a, family_b, parameters):
    """Confronta famiglie solo a parità esatta dei parametri dichiarati."""
    rows, coverage = [], []
    if data.empty:
        return pd.DataFrame(), pd.DataFrame()
    keys = ["task", "scenario_id", *parameters]
    missing = [column for column in keys if column not in data]
    if missing:
        raise ValueError("Metadati necessari al confronto esatto mancanti: " + ", ".join(missing))
    subset = data[data["family"].isin([family_a, family_b])].copy()
    for values, group in subset.groupby(keys, dropna=False, sort=False):
        values = values if isinstance(values, tuple) else (values,)
        metadata = dict(zip(keys, values))
        a = group[group["family"].eq(family_a)]
        b = group[group["family"].eq(family_b)]
        ids_a = a["config_id"].dropna().unique()
        ids_b = b["config_id"].dropna().unique()
        matched = len(ids_a) == 1 and len(ids_b) == 1
        state = "matched" if matched else "missing_family" if not len(ids_a) or not len(ids_b) else "ambiguous_configuration"
        coverage.append({
            **metadata, "family_a": family_a, "family_b": family_b,
            "n_configs_a": len(ids_a), "n_configs_b": len(ids_b), "status": state,
        })
        if state == "ambiguous_configuration":
            raise ValueError("Confronto esatto ambiguo: più configurazioni condividono i parametri " + str(metadata))
        if not matched:
            continue
        for metric in METRICS:
            if metric not in group:
                continue
            result = compare_samples(a, b, metric)
            rows.append({
                **result, **metadata, "metric": metric,
                "family_a": family_a, "family_b": family_b,
                "id_a": ids_a[0], "id_b": ids_b[0],
                "label_a": a["config_label"].iloc[0],
                "label_b": b["config_label"].iloc[0],
                "same_mechanism_debate": False,
            })
    tests = pd.DataFrame(rows)
    return adjust_tests(tests, ["task", "scenario_id", "metric"]), pd.DataFrame(coverage)


def model_baselines(model, data):
    """Tre coordinamenti Original: descrizione e prevalenze appaiate esplorative."""
    runs = _model_runs(model, data, ["Original"])
    prefix = _model_prefix(model, "original")
    groups = ["task", "scenario_id"]
    summary = summary_long(runs, groups + ["base_strategy", "config_id", "config_label"])
    tests = adjust_tests(pairwise_tests(runs, groups), groups + ["metric"])
    winners = winner_summary(runs, tests, groups)
    result = {"runs": runs, "summary": summary, "pairwise": tests, "winners": winners}
    _model_tables({k: v for k, v in result.items() if k != "runs"}, prefix)
    if not runs.empty:
        plot_distributions(runs, f"{model} · Original: Voting, Role, Debate", prefix, metrics=METRICS)
    if not tests.empty:
        pair_labels = tests.copy()
        pair_labels["label_a"] = pair_labels["label_a"].astype(str) + " − " + pair_labels["label_b"].astype(str)
        plot_differences(pair_labels, f"{model} · Original: confronti a coppie A − B", prefix + "_pairwise", metrics=METRICS)
    return result


def model_cache(model, data):
    """Caching per soglia/strategia e confronto esatto C2 − C1."""
    originals_and_cache = _model_runs(model, data, ["Original", "Cache"])
    runs = originals_and_cache[originals_and_cache["phase"].eq("Cache")].copy()
    prefix = _model_prefix(model, "cache")
    summary = summary_long(runs, ["task", "scenario_id", "block", "base_strategy", "cache_threshold", "config_id", "config_label"])
    # Corregge tutte le 51 configurazioni per contesto PRIMA di mostrare la cache.
    full = _model_runs(model, data, ["Original", "Cache", "Distillation"])
    all_reference = adjust_tests(reference_tests(full), ["model_family", "task", "scenario_id", "metric"])
    reference = all_reference[all_reference["phase_a"].eq("Cache")].copy()
    within_groups = ["task", "scenario_id", "block", "base_strategy"]
    within_block = adjust_tests(pairwise_tests(runs, within_groups), within_groups + ["metric"])
    cache_parameters = ["base_strategy", "cache_threshold"]
    if "mechanism_signature" in runs:
        cache_parameters.append("mechanism_signature")
    c1_c2, coverage = _model_matched_families(runs, "C2", "C1", cache_parameters)
    result = {"runs": runs, "summary": summary, "reference": reference, "within_block": within_block, "c1_c2": c1_c2, "coverage": coverage}
    _model_tables({k: v for k, v in result.items() if k != "runs"}, prefix)
    if not runs.empty:
        for block, panel in runs.groupby("block", dropna=False):
            baseline = originals_and_cache[originals_and_cache["phase"].eq("Original")]
            panel = pd.concat([baseline, panel], ignore_index=True)
            plot_distributions(panel, f"{model} · {block}: baseline e soglie cache", prefix + "_" + str(block), metrics=METRICS, row="base_strategy")
    _model_plots_reference(reference, str(model) + " · Cache", prefix)
    if not c1_c2.empty:
        plot_differences(c1_c2, f"{model} · C2 − C1 a soglia e strategia identiche", prefix + "_c2_minus_c1", metrics=METRICS, row="base_strategy")
    return result


def model_distillation(model, data):
    """Distillation del controllo architetturale: baseline, bande e pesi teacher."""
    originals_and_distillation = _model_runs(model, data, ["Original", "Distillation"])
    runs = originals_and_distillation[originals_and_distillation["phase"].eq("Distillation")].copy()
    prefix = _model_prefix(model, "distillation")
    summary = summary_long(runs, ["task", "scenario_id", "family", "base_strategy", "uncertainty_width", "config_id", "config_label"])
    full = _model_runs(model, data, ["Original", "Cache", "Distillation"])
    all_reference = adjust_tests(reference_tests(full), ["model_family", "task", "scenario_id", "metric"])
    reference = all_reference[all_reference["phase_a"].eq("Distillation")].copy()
    groups = ["task", "scenario_id", "base_strategy"]
    within = adjust_tests(pairwise_tests(runs, groups), groups + ["metric"])
    parameters = [
        "base_strategy", "distillation_uncertainty_low", "distillation_uncertainty_high",
        "distillation_teacher_rounds", "distillation_regularization_c",
        "distillation_min_votes_per_class", "distillation_retrain_policy", "distillation_feature_mode",
    ]
    intuitions, coverage = _model_matched_families(runs, "D+I", "D", parameters)
    result = {"runs": runs, "summary": summary, "reference": reference, "within_distillation": within, "intuitions": intuitions, "coverage": coverage}
    _model_tables({k: v for k, v in result.items() if k != "runs"}, prefix)
    if not runs.empty:
        plot_distributions(originals_and_distillation, f"{model} · D e D+I: controllo architetturale", prefix, metrics=METRICS, row="base_strategy")
        print("D usa pesi unitari in tutte le strategie; D+I pesa gli esempi per confidenza, incluso il turno del consenso in Debate. Il F1 descrive i modelli locali federati, non lo student della politica architetturale. In Role cambia anche il prompt del teacher.")
    _model_plots_reference(reference, str(model) + " · Distillation", prefix)
    if not intuitions.empty:
        plot_differences(intuitions, f"{model} · D+I − D a configurazione identica: pesatura teacher", prefix + "_intuitions", metrics=METRICS, row="base_strategy")
    return result


def model_sensitivity(model, data):
    """Sensibilità descrittiva del gate, handoff e overhead computazionale."""
    runs = _model_runs(model, data, ["Cache", "Distillation"])
    prefix = _model_prefix(model, "sensitivity")
    if runs.empty:
        empty = pd.DataFrame()
        result = {"runs": runs, "summary": empty, "overhead": empty}
        _model_tables({"summary": empty, "overhead": empty}, prefix)
        return result
    runs["gate_parameter"] = np.where(runs["phase"].eq("Cache"), runs["cache_threshold"], runs["uncertainty_width"])
    overhead = pd.to_numeric(runs.get("total_surrogate_reasoning_time_s", pd.Series(np.nan, index=runs.index)), errors="coerce")
    decisions = pd.to_numeric(runs.get("adaptive_decisions", pd.Series(np.nan, index=runs.index)), errors="coerce")
    # La distillation registra serve e defer separatamente, non sempre il totale.
    recorded_distillation_decisions = (
        pd.to_numeric(runs.get("surrogate_decisions", pd.Series(np.nan, index=runs.index)), errors="coerce")
        + pd.to_numeric(runs.get("llm_fallbacks", pd.Series(np.nan, index=runs.index)), errors="coerce")
    )
    decisions = decisions.fillna(recorded_distillation_decisions)
    fl_time = pd.to_numeric(runs["total_fl_time_s"], errors="coerce")
    runs["surrogate_overhead_s"] = overhead.where(np.isfinite(overhead))
    runs["surrogate_ms_per_adaptive_decision"] = (1000 * overhead / decisions).where(np.isfinite(overhead) & np.isfinite(decisions) & (decisions > 0))
    runs["surrogate_overhead_pct_fl"] = (100 * overhead / fl_time).where(np.isfinite(overhead) & np.isfinite(fl_time) & (fl_time > 0))
    groups = ["task", "scenario_id", "family", "base_strategy", "config_id", "config_label", "gate_parameter"]
    summary = summary_long(runs, groups)
    overhead_summary = runs.groupby(groups, dropna=False, as_index=False).agg(
        n_runs=("run_id", "count"),
        handoff_n=("handoff_rate", "count"), handoff_mean=("handoff_rate", "mean"), handoff_median=("handoff_rate", "median"),
        overhead_n=("surrogate_overhead_s", "count"), overhead_mean_s=("surrogate_overhead_s", "mean"), overhead_median_s=("surrogate_overhead_s", "median"),
        overhead_ms_per_decision_mean=("surrogate_ms_per_adaptive_decision", "mean"),
        overhead_pct_fl_mean=("surrogate_overhead_pct_fl", "mean"),
    )
    result = {"runs": runs, "summary": summary, "overhead": overhead_summary}
    _model_tables({"summary": summary, "overhead": overhead_summary}, prefix)
    # Solo curve descrittive: non si attribuisce causalità a parametri variati insieme.
    for panel_number, ((task, scenario), task_runs) in enumerate(runs.groupby(["task", "scenario_id"], dropna=False), start=1):
        scenario_code = str(task_runs["scenario_code"].iloc[0]) if "scenario_code" in task_runs else f"S{panel_number}"
        fig, axes = plt.subplots(2, 3, figsize=(17, 9), squeeze=False)
        selected = [
            ("handoff_rate", "Quota di decisioni architetturali servite"),
            ("val_f1", "Validation F1 del modello federato"),
            ("total_fl_time_s", "Tempo FL totale (s)"),
            ("total_agent_time_s", "Tempo agenti (s)"),
            ("total_tokens", "Token totali"),
            ("surrogate_ms_per_adaptive_decision", "Overhead surrogato (ms/decisione adattiva)"),
        ]
        for (family, strategy), panel in task_runs.groupby(["family", "base_strategy"], dropna=False):
            for axis, (metric, label) in zip(axes.flat, selected):
                values = panel.groupby("gate_parameter", dropna=True)[metric].agg(["mean", "median"]).sort_index()
                if values.empty:
                    continue
                line = axis.plot(values.index, values["mean"], marker="D", label=f"{family} · {strategy} · media")[0]
                axis.plot(values.index, values["median"], marker="o", linestyle="--", color=line.get_color(), alpha=.7, label=f"{family} · {strategy} · mediana")
                axis.set_ylabel(label)
                axis.set_xlabel("Soglia τ (C1/C2); ampiezza effettiva banda (D/D+I)")
                axis.grid(alpha=.25)
        axes[0, 0].legend(fontsize=6, ncol=2)
        fig.suptitle(f"{model} · {task} · {scenario_code}: gate, handoff e overhead (descrittivo)")
        fig.tight_layout()
        tag = _model_prefix(str(task) + "_" + scenario_code, "gates")
        with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
            for extension in ("png", "pdf", "svg"):
                fig.savefig(OUTPUT_DIR / (prefix + "_" + tag + "." + extension), dpi=220, bbox_inches="tight")
        plt.show()
        # Le relazioni costo/qualità sono lette lungo l'handoff, senza pooling dei task.
        means = task_runs.groupby(["family", "base_strategy", "config_id"], as_index=False).agg(
            handoff=("handoff_rate", "mean"), f1=("val_f1", "mean"), fl_time=("total_fl_time_s", "mean"), tokens=("total_tokens", "mean")
        )
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        for (family, strategy), panel in means.groupby(["family", "base_strategy"]):
            for axis, (metric, label) in zip(axes, [("f1", "F1 medio"), ("fl_time", "Tempo FL medio (s)"), ("tokens", "Token medi")]):
                axis.scatter(panel["handoff"], panel[metric], label=f"{family} · {strategy}", s=35)
                axis.set(xlabel="Handoff medio", ylabel=label)
                axis.grid(alpha=.25)
        axes[0].legend(fontsize=6, ncol=2)
        fig.suptitle(f"{model} · {task} · {scenario_code}: qualità e costi lungo l’handoff")
        fig.tight_layout()
        with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
            for extension in ("png", "pdf", "svg"):
                fig.savefig(OUTPUT_DIR / (prefix + "_" + tag + "_handoff." + extension), dpi=220, bbox_inches="tight")
        plt.show()
    return result


def model_final(model, data):
    """Tutte le coppie delle configurazioni del teacher, con vincitori verificati."""
    runs = _model_runs(model, data, ["Original", "Cache", "Distillation"])
    prefix = _model_prefix(model, "final")
    groups = ["task", "scenario_id"]
    summary = summary_long(runs, groups + ["family", "base_strategy", "config_id", "config_label"])
    tests = adjust_tests(pairwise_tests(runs, groups), groups + ["metric"])
    winners = winner_summary(runs, tests, groups)
    result = {"runs": runs, "summary": summary, "pairwise": tests, "winners": winners}
    _model_tables({k: v for k, v in result.items() if k != "runs"}, prefix)
    if not runs.empty:
        plot_rankings(runs, f"{model} · tutte le configurazioni: prime 15 medie F1", prefix + "_rankings", metrics=["val_f1"], top_n=15)
        plot_efficiency(runs, f"{model} · qualità e tempo FL: confronto descrittivo", prefix + "_efficiency")
    print(f"{model}: confronti per metrica secondari ed esplorativi, tutti esportati. La graduatoria delle medie è descrittiva; un vincitore appaiato deve prevalere contro ogni alternativa dopo Holm. Il beneficio congiunto contro Original è valutato separatamente nella sezione principale.")
    return result
