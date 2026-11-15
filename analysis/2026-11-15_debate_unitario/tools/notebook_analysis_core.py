"""Strumenti condivisi per confronti riproducibili fra configurazioni FLASH."""

from functools import lru_cache

METRICS = [
    "val_f1", "total_fl_time_s", "total_agent_time_s",
    "total_training_time_s", "total_tokens",
]
METRIC_LABELS = {
    "val_f1": "Validation F1",
    "total_fl_time_s": "Tempo FL totale (s)",
    "total_agent_time_s": "Tempo decisionale totale (s)",
    "total_training_time_s": "Training time totale (s)",
    "total_tokens": "Token totali",
}
LOWER_IS_BETTER = set(METRICS) - {"val_f1"}
F1_MARGIN = QUALITY_LOSS_MARGIN
METRIC_DECIMALS = {"val_f1": 4, "total_fl_time_s": 2, "total_tokens": 0}


def _key_value(value):
    """Normalizza valori mancanti e decimali nelle chiavi delle configurazioni."""
    if value is None or (np.isscalar(value) and pd.isna(value)):
        return None
    if isinstance(value, (float, np.floating)):
        return round(float(value), 8)
    return value


def _mechanism_metadata(row):
    phase = row["experiment_phase"]
    strategy = row["base_strategy"]
    if phase == "Baseline statica":
        return "Static", "Static", "Static", str(strategy), ("Static", strategy)
    if phase == "Baseline LLM":
        return "Original", "Original", "Original", f"Original {strategy}", ("Original", strategy)
    if phase == "Cache":
        match = re.search(r"(?:^|/)EXP_(C\d+)(?:/|$)", row["experiment_id"])
        block = match.group(1) if match else str(row.get("cache_family", "Cache"))
        threshold = _key_value(row.get("cache_threshold"))
        text = f"T{round(threshold * 100):g}" if threshold is not None else "T?"
        signature = _key_value(row.get("mechanism_signature"))
        key = ("Cache", strategy, block, threshold, signature)
        return "Cache", block, block, f"{block} {strategy} {text}", key
    if phase == "Distillation":
        block_match = re.search(r"(?:^|/)(D\d+[^/]*)(?:/|$)", row["experiment_id"])
        block = block_match.group(1) if block_match else "Distillation"
        family = "D+I" if bool(row.get("uses_intuitions", False)) else "D"
        fields = [
            "distillation_uncertainty_low", "distillation_uncertainty_high",
            "distillation_teacher_rounds", "distillation_regularization_c",
            "distillation_min_votes_per_class", "distillation_retrain_policy",
            "distillation_feature_mode", "mechanism_signature",
        ]
        values = tuple(_key_value(row.get(field)) for field in fields)
        low, high, rounds = values[:3]
        width = (high - low) * 100 if low is not None and high is not None else np.nan
        u_text = f"U{width:g}" if np.isfinite(width) else "U?"
        k_text = f"K{rounds:g}" if rounds is not None else "K?"
        return "Distillation", family, block, f"{family} {strategy} {u_text} {k_text}", ("Distillation", strategy, block, family, *values)
    raise ValueError(f"Fase non supportata: {phase}")


def prepare_analysis_data(data):
    """Prepara chiavi e nomi senza aggregare run, task o scenari differenti."""
    frame = data.loc[~data["hdh_variant"].astype(bool)].copy()
    metadata = frame.apply(_mechanism_metadata, axis=1)
    for index, name in enumerate(["phase", "family", "block", "config_label", "match_key"]):
        frame[name] = metadata.map(lambda item: item[index])
    frame["config_id"] = frame["experiment_id"]
    scenario_codes = {value: f"S{index}" for index, value in enumerate(sorted(frame["scenario_id"].unique()), start=1)}
    frame["scenario_code"] = frame["scenario_id"].map(scenario_codes)
    frame["uncertainty_width"] = (
        frame["distillation_uncertainty_high"] - frame["distillation_uncertainty_low"]
    ).round(8)
    frame["handoff_rate"] = 0.0
    for phase, column in [("Cache", "cache_hit_rate"), ("Distillation", "surrogate_decision_rate")]:
        mask = frame["phase"].eq(phase)
        frame.loc[mask, "handoff_rate"] = frame.loc[mask, column]
    keys = ["model_family", "task", "scenario_id", "config_id", "run_id"]
    if frame.duplicated(keys).any():
        raise ValueError("Run duplicate dopo la preparazione: impossibile appaiare i campioni.")
    # Labels remain concise; a suffix distinguishes future configurations with
    # additional parameters without silently combining them in a boxplot.
    inventory = frame[["model_family", "config_id", "config_label"]].drop_duplicates()
    for _, group in inventory.groupby(["model_family", "config_label"]):
        if len(group) > 1:
            for number, config_id in enumerate(sorted(group["config_id"]), start=1):
                mask = frame["model_family"].eq(group.iloc[0]["model_family"]) & frame["config_id"].eq(config_id)
                frame.loc[mask, "config_label"] += f" [cfg {number}]"
    return frame.reset_index(drop=True)


def _group_items(frame, columns):
    if not columns:
        return [((), frame)]
    grouper = columns[0] if len(columns) == 1 else columns
    return frame.groupby(grouper, dropna=False, sort=True)


def _context(key, columns):
    values = (key,) if len(columns) == 1 else key
    return dict(zip(columns, values)) if columns else {}


def summary_long(data, group_cols):
    """Statistiche descrittive con numerosità valida distinta per ogni metrica."""
    rows = []
    for key, group in _group_items(data, group_cols):
        context = _context(key, group_cols)
        for metric in METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").to_numpy(float)
            values = values[np.isfinite(values)]
            n = len(values)
            mean = float(values.mean()) if n else np.nan
            std = float(values.std(ddof=1)) if n > 1 else np.nan
            rows.append({**context, "metric": metric, "n": n, "mean": mean,
                         "median": float(np.median(values)) if n else np.nan,
                         "std": std,
                         "q25": float(np.quantile(values, .25)) if n else np.nan,
                         "q75": float(np.quantile(values, .75)) if n else np.nan})
    return pd.DataFrame(rows)


@lru_cache(maxsize=1024)
def exact_success_pvalue(successes, trials):
    """H0: q <= 1/2; tutte le prove, inclusi i pareggi, restano nel denominatore."""
    return float(stats.binomtest(int(successes), int(trials), .5, alternative="greater").pvalue)


def align_run_pairs(a, b, metrics, require_complete=False):
    for frame in (a, b):
        if frame["run_id"].duplicated().any():
            raise ValueError("run_id duplicato: appaiamento non univoco.")
    left, right = a[["run_id", *metrics]].copy(), b[["run_id", *metrics]].copy()
    for frame in (left, right):
        for metric in metrics:
            frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    aligned = left.merge(right, on="run_id", validate="one_to_one", suffixes=("_a", "_b")).sort_values("run_id")
    columns = [f"{metric}_{side}" for metric in metrics for side in ["a", "b"]]
    finite = np.isfinite(aligned[columns]).all(axis=1)
    if require_complete and (len(aligned) != len(a) or len(aligned) != len(b) or not finite.all()):
        raise ValueError("Il confronto congiunto richiede tutte le coppie e tutte le metriche finite.")
    return aligned.loc[finite].reset_index(drop=True)


def paired_difference(x, y, metric):
    """Precisione registrata per F1/FL/token; tolleranza 1e-8 per altri tempi."""
    decimals = METRIC_DECIMALS.get(metric)
    if decimals is not None:
        scale = 10 ** decimals
        return (np.rint(np.asarray(x) * scale) - np.rint(np.asarray(y) * scale)) / scale
    return np.round(np.asarray(x) - np.asarray(y), 8)


def compare_samples(a, b, metric):
    """Confronto secondario: prevalenza appaiata bilaterale, non differenza media."""
    aligned = align_run_pairs(a, b, [metric])
    x, y = aligned[f"{metric}_a"].to_numpy(float), aligned[f"{metric}_b"].to_numpy(float)
    n = len(aligned)
    result = {
        "n_a": int(np.isfinite(pd.to_numeric(a[metric], errors="coerce")).sum()),
        "n_b": int(np.isfinite(pd.to_numeric(b[metric], errors="coerce")).sum()), "n_pairs": n,
        "mean_a": float(x.mean()) if n else np.nan,
        "mean_b": float(y.mean()) if n else np.nan,
        "median_a": float(np.median(x)) if n else np.nan,
        "median_b": float(np.median(y)) if n else np.nan,
        "delta": float((x - y).mean()) if n else np.nan,
        "difference_q25": np.nan, "difference_q75": np.nan, "median_difference": np.nan,
        "p_raw": np.nan, "p_win_a_raw": np.nan, "p_win_b_raw": np.nan,
        "n_wins_a": 0, "n_wins_b": 0, "n_ties": n, "paired_direction": "unresolved",
        "a12": np.nan, "effect_a": np.nan,
        "test": "exact_paired_binomial_two_directions", "analysis_role": "secondary_exploratory",
    }
    if n < 2:
        result["test"] = "insufficient_pairs"
        return result
    delta = paired_difference(x, y, metric)
    favourable = -delta if metric in LOWER_IS_BETTER else delta
    wins_a, wins_b = int((favourable > 0).sum()), int((favourable < 0).sum())
    result.update(n_wins_a=wins_a, n_wins_b=wins_b, n_ties=int((favourable == 0).sum()),
                  paired_direction="A" if wins_a > n / 2 else "B" if wins_b > n / 2 else "unresolved")
    result["p_win_a_raw"] = exact_success_pvalue(wins_a, n)
    result["p_win_b_raw"] = exact_success_pvalue(wins_b, n)
    result["p_raw"] = min(1.0, 2 * min(result["p_win_a_raw"], result["p_win_b_raw"]))
    result["difference_q25"], result["difference_q75"] = np.quantile(delta, [.25, .75])
    result["median_difference"] = float(np.median(delta))
    cross = paired_difference(x[:, None], y[None, :], metric)
    result["a12"] = float(np.mean((cross > 0) + .5 * (cross == 0)))
    result["effect_a"] = 1 - result["a12"] if metric in LOWER_IS_BETTER else result["a12"]
    return result


def adjust_tests(tests, group_cols):
    """Holm per l'intera famiglia secondaria; nessun filtro sui risultati mostrati."""
    frame = tests.copy()
    columns = [
        ("p_raw", "p_holm", "significant"),
    ]
    for raw, adjusted, decision in columns:
        frame[adjusted] = np.nan
        frame[decision] = False
    frame["holm_family_size"] = 0
    if frame.empty:
        return frame
    for _, group in _group_items(frame, group_cols):
        frame.loc[group.index, "holm_family_size"] = len(group)
        for raw, adjusted, decision in columns:
            if raw not in frame:
                continue
            indices = group.index[np.isfinite(pd.to_numeric(group[raw], errors="coerce"))]
            if len(indices):
                finite = np.isfinite(pd.to_numeric(group[raw], errors="coerce"))
                # Un confronto non valutabile rimane nella dimensione della famiglia.
                work = np.where(finite, group[raw], 1.0)
                reject, corrected, _, _ = multipletests(work, alpha=ALPHA, method="holm")
                frame.loc[indices, adjusted] = corrected[finite]
                frame.loc[indices, decision] = reject[finite]
    return frame


def pairwise_tests(data, group_cols, metrics=METRICS):
    """Tutte le coppie di configurazioni, senza selezione preliminare dei vincitori."""
    rows = []
    for key, group in _group_items(data, group_cols):
        groups = list(group.groupby("config_id", sort=True))
        for (id_a, a), (id_b, b) in combinations(groups, 2):
            for metric in metrics:
                rows.append({**_context(key, group_cols), "id_a": id_a, "id_b": id_b,
                             "label_a": a["config_label"].iloc[0], "label_b": b["config_label"].iloc[0],
                             "metric": metric, **compare_samples(a, b, metric)})
    return pd.DataFrame(rows)


def reference_tests(data, metrics=METRICS):
    """Ogni tecnica rispetto alla baseline Original dello stesso coordinamento."""
    rows = []
    group_cols = ["model_family", "task", "scenario_id", "base_strategy"]
    for key, group in _group_items(data, group_cols):
        original = group[group["phase"].eq("Original")]
        if original["config_id"].nunique() != 1:
            raise ValueError(f"Baseline Original assente o ambigua: {key}")
        for config_id, new in group[group["phase"].isin(["Cache", "Distillation"])].groupby("config_id"):
            descriptor = new.iloc[0]
            for metric in metrics:
                rows.append({**_context(key, group_cols), "family_a": descriptor["family"],
                             "phase_a": descriptor["phase"], "block_a": descriptor["block"],
                             "id_a": config_id, "id_b": original["config_id"].iloc[0],
                             "label_a": descriptor["config_label"], "label_b": original["config_label"].iloc[0],
                             "metric": metric, **compare_samples(new, original, metric)})
    return pd.DataFrame(rows)


def winner_summary(data, tests, group_cols, metrics=METRICS):
    """Media descrittiva separata da eventuale prevalenza appaiata contro tutti."""
    rows = []
    for key, group in _group_items(data, group_cols):
        context = _context(key, group_cols)
        panel = tests.copy()
        for column, value in context.items():
            panel = panel[panel[column].eq(value)]
        for metric in metrics:
            means = group.groupby("config_id")[metric].mean().dropna()
            if means.empty:
                continue
            means = means.sort_values(ascending=metric in LOWER_IS_BETTER, kind="stable")
            candidate = means.index[0]
            run = group[group["config_id"].eq(candidate)]
            metric_tests = panel[panel["metric"].eq(metric)]
            n_candidates = len(means)
            def victories(config):
                comparisons = metric_tests[metric_tests["id_a"].eq(config) | metric_tests["id_b"].eq(config)]
                wins = losses = 0
                for _, comparison in comparisons.iterrows():
                    if not comparison["significant"]:
                        continue
                    side = "A" if comparison["id_a"] == config else "B"
                    wins += int(comparison["paired_direction"] == side)
                    losses += int(comparison["paired_direction"] not in [side, "unresolved"])
                return len(comparisons), wins, losses
            _, wins, losses = victories(candidate)
            champions = []
            for config in means.index:
                count, wins_config, _ = victories(config)
                if n_candidates > 1 and count == n_candidates - 1 and wins_config == n_candidates - 1:
                    champions.append(group.loc[group["config_id"].eq(config), "config_label"].iloc[0])
            label = run["config_label"].iloc[0]
            rows.append({**context, "metric": metric, "best_by_mean": label,
                         "best_mean": float(means.iloc[0]), "best_median": float(run[metric].median()),
                         "n_candidates": n_candidates, "significant_wins": wins,
                         "significant_losses": losses,
                         "statistical_winner": champions[0] if len(champions) == 1 else "Non dimostrato",
                         "analysis_role": "secondary_exploratory",
                         "status": "Prevalenza appaiata contro tutte le alternative dopo Holm" if len(champions) == 1 else "Migliore per media descrittivo; nessun vincitore appaiato unico dimostrato"})
    return pd.DataFrame(rows)


def show_table(frame, name, max_rows=24):
    """Esporta tutte le righe, limitando soltanto l'anteprima nel notebook."""
    path = OUTPUT_DIR / f"{name}.csv"
    frame.to_csv(path, index=False)
    print(f"{name}: {len(frame)} righe; tabella completa in {path.name}")
    if not frame.empty:
        display(frame.head(max_rows).round(6))
