"""Confronti fra teacher e rispetto alle baseline statiche, su run_df vivo."""


def _cross_token(value):
    return "".join(character if character.isalnum() else "_" for character in str(value))


def _cross_summary(data):
    columns = [
        "model_family", "task", "scenario_id", "phase", "family", "block",
        "base_strategy", "config_id", "config_label",
    ]
    return summary_long(data, columns) if not data.empty else pd.DataFrame()


def cross_model_phase(data, phase):
    """Qwen meno DeepSeek a configurazione, task e scenario identici."""
    if phase not in {"Original", "Cache", "Distillation"}:
        raise ValueError(f"Fase cross-model non prevista: {phase}")
    models = ["Qwen_32B", "DeepSeek"]
    runs = data[data["phase"].eq(phase) & data["model_family"].isin(models)].copy()
    rows, inventory = [], []
    for keys, group in runs.groupby(
        ["task", "scenario_id", "match_key"], dropna=False, sort=False
    ):
        task, scenario, match_key = keys
        selections = {model: group[group["model_family"].eq(model)] for model in models}
        counts = {model: part["config_id"].nunique() for model, part in selections.items()}
        status = "matched" if all(counts[model] == 1 for model in models) else "missing_model"
        if any(count > 1 for count in counts.values()):
            status = "ambiguous_config"
        inventory.append({
            "phase": phase, "task": task, "scenario_id": scenario,
            "match_key": repr(match_key), "status": status,
            "n_config_qwen": counts[models[0]], "n_config_deepseek": counts[models[1]],
            "n_run_qwen": len(selections[models[0]]),
            "n_run_deepseek": len(selections[models[1]]),
            "configs_qwen": " | ".join(selections[models[0]]["config_id"].astype(str).unique()),
            "configs_deepseek": " | ".join(selections[models[1]]["config_id"].astype(str).unique()),
        })
        if status != "matched":
            continue
        a, b = selections[models[0]], selections[models[1]]
        descriptor_a, descriptor_b = a.iloc[0], b.iloc[0]
        for metric in METRICS:
            result = compare_samples(a, b, metric)
            rows.append({
                **result, "kind": "cross_model", "phase": phase,
                "task": task, "scenario_id": scenario, "match_key": repr(match_key),
                "model_a": models[0], "model_b": models[1],
                "id_a": descriptor_a["config_id"], "id_b": descriptor_b["config_id"],
                "label_a": descriptor_a["config_label"], "label_b": descriptor_b["config_label"],
                "base_strategy": descriptor_a["base_strategy"],
                "family_a": descriptor_a["family"], "family_b": descriptor_b["family"],
                "block_a": descriptor_a["block"], "block_b": descriptor_b["block"],
                "metric": metric,
            })
    prefix = f"cross_model_{_cross_token(phase).lower()}"
    coverage = pd.DataFrame(inventory)
    summary = _cross_summary(runs)
    tests = adjust_tests(pd.DataFrame(rows), ["phase", "task", "scenario_id", "metric"])
    show_table(coverage, f"{prefix}_coverage")
    if not coverage.empty and coverage["status"].eq("ambiguous_config").any():
        raise ValueError(
            f"{phase}: match_key identifica più configurazioni nello stesso modello; "
            f"consultare {prefix}_coverage.csv. Nessun pooling è consentito."
        )
    show_table(summary, f"{prefix}_summary")
    show_table(tests, f"{prefix}_tests")
    # Una figura per metrica/blocco/scenario; strategie in righe, task in colonne.
    for scenario, scenario_runs in runs.groupby("scenario_id", dropna=False, sort=False):
        scenario_code = str(scenario_runs["scenario_code"].iloc[0]) if "scenario_code" in scenario_runs else "S1"
        for block, block_runs in scenario_runs.groupby("block", dropna=False, sort=False):
            plot_data = block_runs.copy()
            plot_data["comparison_label"] = (
                plot_data["config_label"].astype(str) + " · " + plot_data["model_family"].astype(str)
            )
            suffix = f"{prefix}_{_cross_token(scenario_code)}_{_cross_token(block)}"
            title = f"Qwen e DeepSeek — {phase} — {block} — {scenario_code}"
            plot_distributions(
                plot_data, title, f"{suffix}_distributions", metrics=METRICS,
                category="comparison_label", row="base_strategy" if phase != "Original" else None,
            )
            if not tests.empty:
                panel = tests[
                    tests["scenario_id"].eq(scenario) & tests["block_a"].eq(block)
                ]
                plot_differences(
                    panel, f"{title}: Qwen − DeepSeek", f"{suffix}_forest",
                    metrics=METRICS, row="base_strategy" if phase != "Original" else None,
                )
    return {"kind": "cross_model", "phase": phase, "runs": runs,
            "tests": tests, "summary": summary, "coverage": coverage}


def models_vs_static(data):
    """Ogni configurazione LLM contro ogni baseline statica nello stesso scenario."""
    metrics = [metric for metric in METRICS if metric != "total_tokens"]
    llm = data[
        data["model_family"].isin(["Qwen_32B", "DeepSeek"])
        & data["phase"].isin(["Original", "Cache", "Distillation"])
    ].copy()
    static = data[data["phase"].eq("Static")].copy()
    rows, inventory = [], []
    for keys, a in llm.groupby(
        ["model_family", "task", "scenario_id", "config_id"], dropna=False, sort=False
    ):
        model, task, scenario, config_id = keys
        descriptor = a.iloc[0]
        references = static[static["task"].eq(task) & static["scenario_id"].eq(scenario)]
        for strategy in ["Never", "Random", "Expert-Driven"]:
            selected = references[references["base_strategy"].eq(strategy)]
            n_configs = selected["config_id"].nunique()
            inventory.append({
                "model": model, "phase": descriptor["phase"], "family": descriptor["family"],
                "task": task, "scenario_id": scenario, "config_id": config_id,
                "config_label": descriptor["config_label"], "static_strategy": strategy,
                "n_static_configs": n_configs,
                "status": "matched" if n_configs else "missing_static",
                "n_llm_runs": len(a), "n_static_runs": len(selected),
            })
            for static_id, b in selected.groupby("config_id", sort=False):
                reference = b.iloc[0]
                for metric in metrics:
                    result = compare_samples(a, b, metric)
                    rows.append({
                        **result, "kind": "models_vs_static", "model": model,
                        "phase": descriptor["phase"], "family": descriptor["family"],
                        "family_a": descriptor["family"], "block_a": descriptor["block"],
                        "task": task, "scenario_id": scenario,
                        "base_strategy": descriptor["base_strategy"], "static_strategy": strategy,
                        "id_a": config_id, "id_b": static_id,
                        "label_a": descriptor["config_label"], "label_b": reference["config_label"],
                        "model_a": model, "model_b": "Senza LLM", "metric": metric,
                    })
    tests = adjust_tests(pd.DataFrame(rows), ["model", "task", "scenario_id", "metric"])
    coverage = pd.DataFrame(inventory)
    summary = summary_long(
        pd.concat([llm, static], ignore_index=True),
        ["model_family", "task", "scenario_id", "phase", "family", "block",
         "base_strategy", "config_id", "config_label"],
    )
    summary = summary[summary["metric"].isin(metrics)] if not summary.empty else summary
    show_table(coverage, "models_vs_static_coverage")
    show_table(summary, "models_vs_static_summary")
    show_table(tests, "models_vs_static_tests")
    # Tutti i test sono esportati: i grafici compatti sono riepiloghi descrittivi.
    for scenario, group in pd.concat([llm, static], ignore_index=True).groupby(
        "scenario_id", dropna=False, sort=False
    ):
        scenario_code = str(group["scenario_code"].iloc[0]) if "scenario_code" in group else "S1"
        plot_data = group.copy()
        plot_data["config_label"] = (
            plot_data["model_family"].astype(str) + " · " + plot_data["config_label"].astype(str)
        )
        plot_rankings(
            plot_data, f"LLM e baseline statiche — {scenario_code}",
            f"models_vs_static_{_cross_token(scenario_code)}_descriptive", metrics=metrics, top_n=15,
        )
    return {"kind": "models_vs_static", "runs": llm, "tests": tests,
            "summary": summary, "coverage": coverage}


def cross_model_summary(results):
    """Confronti secondari fra teacher; nessuna non inferiorità della media."""
    parts = list(results.values())
    frames = [part["tests"] for part in parts if part.get("kind") == "cross_model" and not part["tests"].empty]
    tests = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    rows, estimates = [], []
    if not tests.empty:
        for (phase, task, metric), group in tests.groupby(["phase", "task", "metric"], sort=False):
            for model, side, direction in [("Qwen_32B", "A", 1), ("DeepSeek", "B", -1)]:
                favourable_mean = group["delta"] * (-1 if metric in LOWER_IS_BETTER else 1) * direction > 0
                rows.append({
                    "phase": phase, "task": task, "metric": metric, "model": model,
                    "n_comparisons": len(group), "wins_by_mean_descriptive": int(favourable_mean.sum()),
                    "paired_prevalence_supported_secondary": int((group["significant"] & group["paired_direction"].eq(side)).sum()),
                    "interpretation": "Esplorativo per metrica; non una classifica globale né il test congiunto FLASH–Original.",
                })
        for key, group in tests.groupby(["phase", "task", "scenario_id", "id_a", "id_b"], dropna=False):
            phase, task, scenario, id_a, id_b = key
            item = {"phase": phase, "task": task, "scenario_id": scenario, "id_qwen": id_a, "id_deepseek": id_b}
            for _, metric in group.iterrows():
                name = metric["metric"]
                item[f"mean_delta_{name}_qwen_minus_deepseek"] = metric["delta"]
                item[f"p_holm_{name}_secondary"] = metric["p_holm"]
            estimates.append(item)
    summary, descriptive = pd.DataFrame(rows), pd.DataFrame(estimates)
    inventories = [part["coverage"].assign(result_kind=part.get("kind", ""))
                   for part in parts if not part.get("coverage", pd.DataFrame()).empty]
    coverage = pd.concat(inventories, ignore_index=True) if inventories else pd.DataFrame()
    show_table(summary, "cross_model_decision_counts")
    show_table(descriptive, "cross_model_quality_cost_descriptive")
    show_table(coverage, "cross_model_all_coverage")
    print("Medie descrittive separate dalle prevalenze appaiate esplorative. Nessun test sulla non inferiorità della media, nessuna equivalenza e nessun vincitore globale dedotto contando vittorie.")
    return {"kind": "cross_model_summary", "tests": tests, "summary": summary,
            "coverage": coverage, "quality_cost_descriptive": descriptive}
