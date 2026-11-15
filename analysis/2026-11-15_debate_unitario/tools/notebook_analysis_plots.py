"""Grafici condivisi: stessa presentazione per entrambi i teacher."""


def _slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower()


def _save_plot(figure, name):
    figure.tight_layout(rect=[0, 0.04, 1, .97])
    with plt.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        for extension in ("png", "pdf", "svg"):
            figure.savefig(OUTPUT_DIR / f"{_slug(name)}.{extension}", dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(figure)


def _plot_panels(data, row=None):
    scenarios = sorted(data["scenario_id"].dropna().unique())
    tasks = [task for task in TASK_ORDER if task in data["task"].unique()]
    row_values = list(data[row].dropna().unique()) if row else [None]
    return scenarios, tasks, row_values


def plot_distributions(data, title, prefix, metrics=METRICS, category="config_label", row=None):
    """Boxplot: mediana nera, media rossa e punti per tutte le singole run."""
    if data.empty:
        print(f"Nessun dato per {title}")
        return
    scenarios, tasks, row_values = _plot_panels(data, row)
    for scenario_number, scenario in enumerate(scenarios, 1):
        for metric in metrics:
            fig, axes = plt.subplots(len(row_values), len(tasks), figsize=(7 * len(tasks), 4.2 * len(row_values)), squeeze=False)
            for i, row_value in enumerate(row_values):
                for j, task in enumerate(tasks):
                    axis = axes[i, j]
                    subset = data[data["task"].eq(task) & data["scenario_id"].eq(scenario)]
                    if row:
                        subset = subset[subset[row].eq(row_value)]
                    subset = subset[np.isfinite(subset[metric])]
                    if subset.empty:
                        axis.set_axis_off()
                        continue
                    labels = subset[category].drop_duplicates().tolist()
                    labels = sorted(labels, key=lambda value: (not str(value).startswith("Original"), str(value)))
                    sns.boxplot(data=subset, x=category, y=metric, order=labels, color="#9ABAD4", showfliers=False, ax=axis)
                    sns.stripplot(data=subset, x=category, y=metric, order=labels, color="#242424", alpha=.48, jitter=.12, size=3, ax=axis)
                    summary = subset.groupby(category)[metric].agg(["mean", "median"]).reindex(labels)
                    axis.scatter(range(len(labels)), summary["mean"], marker="D", s=34, color="crimson", zorder=5, label="Media")
                    axis.scatter(range(len(labels)), summary["median"], marker="_", s=160, linewidths=2.5, color="black", zorder=6, label="Mediana")
                    axis.set(title=f"{task}" + (f" · {row_value}" if row else ""), xlabel="", ylabel=METRIC_LABELS.get(metric, metric))
                    axis.tick_params(axis="x", rotation=35)
                    axis.legend(fontsize=8)
            fig.suptitle(f"{title} — {METRIC_LABELS.get(metric, metric)} · scenario {scenario_number}")
            _save_plot(fig, f"{prefix}_{metric}_s{scenario_number}")


def plot_differences(tests, title, prefix, metrics=METRICS, row=None):
    """Medie A−B e quartili delle differenze; p-value sulla prevalenza, non sulla media."""
    if tests.empty:
        return
    scenarios, tasks, row_values = _plot_panels(tests, row)
    for scenario_number, scenario in enumerate(scenarios, 1):
        for metric in metrics:
            view = tests[tests["metric"].eq(metric) & tests["scenario_id"].eq(scenario)]
            if view.empty:
                continue
            largest = max((len(view[view["task"].eq(task)]) for task in tasks), default=1)
            height = max(4.2, min(16, .30 * largest / max(len(row_values), 1) + 1.8))
            fig, axes = plt.subplots(len(row_values), len(tasks), figsize=(7.5 * len(tasks), height * len(row_values)), squeeze=False)
            for i, row_value in enumerate(row_values):
                for j, task in enumerate(tasks):
                    axis = axes[i, j]
                    panel = view[view["task"].eq(task)]
                    if row:
                        panel = panel[panel[row].eq(row_value)]
                    panel = panel.dropna(subset=["delta", "difference_q25", "difference_q75"]).sort_values("label_a")
                    if panel.empty:
                        axis.set_axis_off()
                        continue
                    y_values = np.arange(len(panel))[::-1]
                    for y, (_, item) in zip(y_values, panel.iterrows()):
                        color = "#228354" if item["significant"] else "#777777"
                        axis.hlines(y, item["difference_q25"], item["difference_q75"], color=color, linewidth=1.5)
                        axis.scatter(item["delta"], y, color=color, s=26, zorder=3)
                        p_text = f"{item['p_holm']:.3g}" if pd.notna(item["p_holm"]) else "NA"
                        axis.text(.99, y, f"pH={p_text}; A wins {int(item['n_wins_a'])}/{int(item['n_pairs'])}", transform=axis.get_yaxis_transform(), ha="right", va="center", fontsize=7, color=color)
                    axis.axvline(0, color="black", linestyle="--", linewidth=1)
                    axis.set_yticks(y_values, panel["label_a"])
                    axis.set(title=f"{task}" + (f" · {row_value}" if row else ""), xlabel="Delta medio A − B; barre = quartili delle differenze")
                    axis.grid(axis="x", alpha=.25)
            direction = "positivo favorisce A" if metric == "val_f1" else "negativo favorisce A"
            fig.suptitle(f"{title} — {METRIC_LABELS.get(metric, metric)}\nMedie descrittive: {direction}; verde = prevalenza appaiata dopo Holm, test secondario")
            _save_plot(fig, f"{prefix}_{metric}_s{scenario_number}")


def plot_rankings(data, title, prefix, metrics=("val_f1",), top_n=15):
    """Top descrittivo per media; i test comprendono comunque tutte le configurazioni."""
    summary = summary_long(data, ["task", "scenario_id", "config_id", "config_label"])
    for scenario_number, scenario in enumerate(sorted(data["scenario_id"].unique()), 1):
        for metric in metrics:
            fig, axes = plt.subplots(1, len(TASK_ORDER), figsize=(16, max(5, .38 * top_n)), squeeze=False)
            for axis, task in zip(axes.flat, TASK_ORDER):
                panel = summary[summary["task"].eq(task) & summary["scenario_id"].eq(scenario) & summary["metric"].eq(metric)].sort_values("mean", ascending=metric in LOWER_IS_BETTER).head(top_n)
                y = np.arange(len(panel))[::-1]
                axis.hlines(y, panel["q25"], panel["q75"], color="#6797BB")
                axis.scatter(panel["mean"], y, marker="D", color="crimson", label="Media")
                axis.scatter(panel["median"], y, marker="|", color="black", label="Mediana")
                axis.set_yticks(y, panel["config_label"])
                axis.set(title=task, xlabel=METRIC_LABELS[metric])
                axis.legend(fontsize=8)
            fig.suptitle(f"{title} — prime {top_n} per media (descrittivo; barre = quartili delle run)")
            _save_plot(fig, f"{prefix}_{metric}_s{scenario_number}")


def plot_efficiency(data, title, prefix):
    """Qualità e tempo sulle medie; nessuna equivalenza dedotta dalla vicinanza dei punti."""
    summary = data.groupby(["task", "scenario_id", "config_id", "config_label", "family", "base_strategy"], as_index=False).agg(f1=("val_f1", "mean"), fl_time=("total_fl_time_s", "mean"), tokens=("total_tokens", "mean"))
    for number, scenario in enumerate(sorted(data["scenario_id"].unique()), 1):
        fig, axes = plt.subplots(1, len(TASK_ORDER), figsize=(16, 5), squeeze=False)
        for axis, task in zip(axes.flat, TASK_ORDER):
            panel = summary[summary["task"].eq(task) & summary["scenario_id"].eq(scenario)]
            sns.scatterplot(data=panel, x="fl_time", y="f1", hue="family", style="base_strategy", s=65, ax=axis)
            axis.set(title=task, xlabel="Tempo FL totale medio (s)", ylabel="F1 medio")
            axis.legend(fontsize=7)
        fig.suptitle(f"{title} — qualità e tempo, descrittivo")
        _save_plot(fig, f"{prefix}_efficiency_s{number}")
