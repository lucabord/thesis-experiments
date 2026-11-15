#!/usr/bin/env python3
"""Reproduce final Chapter 5 figures from the audited current-data tables only."""
from __future__ import annotations

import hashlib
import os
import tempfile
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'chapter5-matplotlib-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = Path(os.environ.get('THESIS_ANALYSIS_OUTPUT_DIR', str(ROOT / 'statistical_analysis_2026-11-15_debate_unitario')))
OUT = ANALYSIS / 'publication_figures'
DEST = ANALYSIS / 'thesis_images'
SOURCES = [ANALYSIS / 'flash_joint_tests.csv', ANALYSIS / 'supplementary/selected_effects.csv']
MARKERS = {'C1': 'o', 'C2': 's', 'D': '^', 'D+I': 'D'}
CODES = {'negligible': 'N', 'small': 'S', 'medium': 'M', 'large': 'L'}
CONTEXTS = [
    ('FashionMNIST', 'DeepSeek', 'fashionmnist_deepseek'),
    ('FashionMNIST', 'Qwen_32B', 'fashionmnist_qwen'),
    ('AG News', 'DeepSeek', 'ag_news_deepseek'),
    ('AG News', 'Qwen_32B', 'ag_news_qwen'),
]
XLIM = (-67, 43)
YLIM = (-0.0116, 0.0105)
NORM = Normalize(vmin=-20, vmax=60)
CMAP = plt.get_cmap('viridis')
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8,
    'axes.labelsize': 8.4, 'axes.titlesize': 9.1,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .65, 'xtick.labelsize': 7.7, 'ytick.labelsize': 7.7,
    'xtick.major.width': .6, 'ytick.major.width': .6,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
})


def boolean(series):
    return series.astype(str).str.lower().eq('true')


def save(fig, stem):
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(OUT / f'{stem}.{ext}', bbox_inches='tight', pad_inches=.025,
                    dpi=240, metadata={'Creator': 'Chapter 5 current-data pipeline'} if ext == 'pdf' else None)
    shutil.copy2(OUT / f'{stem}.pdf', DEST / f'{stem}.pdf')
    plt.close(fig)


def evidence(selected, task, stem):
    rows = selected[selected.task.eq(task)].sort_values('candidate_number')
    n = len(rows)
    height = 1.05 + n * .37
    fig = plt.figure(figsize=(6.55, height))
    # Each row is one experiment configuration; all figures use identical horizontal columns.
    gs = fig.add_gridspec(1, 6, left=.006, right=.994, bottom=.16, top=.71,
                          width_ratios=[3.0, 1.82, .95, 1.40, 1.20, 1.25], wspace=.08)
    axes = [fig.add_subplot(gs[0, j]) for j in range(6)]
    for ax in axes:
        ax.set_ylim(n-.5, -.5)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([])
    for ax, title in zip(axes, ['Configuration', 'Joint success', r'$p_H$', r'$\Delta F1$ / A', 'Time % / A', 'Tokens % / A']):
        ax.set_title(title, loc='left' if ax == axes[0] else 'center', fontsize=8.0, pad=12)
    prob = axes[1]
    prob.set_xlim(.40, 1.19)
    prob.set_xticks([.5, .75, 1.0], ['0.50', '0.75', '1.00'])
    prob.tick_params(axis='x', length=2, pad=3, labelsize=7.2)
    prob.spines['bottom'].set_visible(True)
    prob.axvline(.5, color='.58', linestyle=(0, (3, 2)), linewidth=.7, zorder=0)
    for y, (_, row) in enumerate(rows.iterrows()):
        teacher = 'Qwen' if row.model_family == 'Qwen_32B' else 'DeepSeek'
        label = f'{row.candidate_id}  {teacher}  {row.label_a.strip()}'
        axes[0].text(0, y, label, ha='left', va='center', fontsize=7.9)
        low, frac = row.success_lower_context_bonferroni, row.success_fraction
        prob.plot([low, frac], [y, y], color='.20', lw=1.45, zorder=2)
        prob.plot([low, low], [y-.10, y+.10], color='.20', lw=.9, zorder=3)
        prob.scatter([frac], [y], marker=MARKERS[row.family_a], color='#245b75',
                     s=23, edgecolors='white', linewidths=.35, zorder=4)
        prob.text(1.035, y, f'{int(row.n_joint_success)}/{int(row.n_pairs_x)}', va='center', fontsize=7.5)
        axes[2].text(.5, y, f'{row.p_joint_holm_context:.4f}', ha='center', va='center', fontsize=7.8)
        vals = [
            f'{row.mean_f1_difference:+.5f} {CODES[row.val_f1_a12_effect_label]}',
            f'{row.time_saving_pct:.1f} {CODES[row.total_fl_time_s_a12_effect_label]}',
            f'{row.token_saving_pct:.1f} {CODES[row.total_tokens_a12_effect_label]}',
        ]
        for ax, val in zip(axes[3:], vals):
            ax.text(.5, y, val, ha='center', va='center', fontsize=7.8)
    fig.text(.006, .94, 'AG_NEWS' if task == 'AG News' else task, fontsize=10, fontweight='bold', va='top')
    save(fig, stem)


def pareto(joint, selected, task, teacher, stem):
    rows = joint[joint.task.eq(task) & joint.model_family.eq(teacher)]
    assert len(rows) == 51
    supported = rows[boolean(rows.supported_in_context)]
    unsupported = rows[~boolean(rows.supported_in_context)]
    fig, ax = plt.subplots(figsize=(3.12, 2.60), layout='constrained')
    ax.grid(color='.91', linewidth=.55, zorder=0)
    ax.axhline(-.01, color='.52', lw=.75, linestyle=(0, (3, 3)), zorder=1)
    ax.axvline(0, color='.75', lw=.65, zorder=1)
    for family, marker in MARKERS.items():
        u = unsupported[unsupported.family_a.eq(family)]
        ax.scatter(u.time_saving_pct, u.mean_f1_difference, s=17, marker=marker,
                   color='.72', edgecolors='white', linewidths=.3, alpha=.8, zorder=2)
        s = supported[supported.family_a.eq(family)]
        ax.scatter(s.time_saving_pct, s.mean_f1_difference, s=36, marker=marker,
                   c=s.token_saving_pct, cmap=CMAP, norm=NORM,
                   edgecolors='.20', linewidths=.45, zorder=4)
    frontier = supported[boolean(supported.on_quality_time_frontier_eligible)].sort_values('time_saving_pct')
    ax.plot(frontier.time_saving_pct, frontier.mean_f1_difference,
            color='.20', lw=.9, linestyle=(0, (4, 2)), zorder=3)
    names = selected[selected.task.eq(task) & selected.model_family.eq(teacher)].set_index('id_a')['candidate_id'].to_dict()
    # Labels sit above the frontier; offsets keep the two close DeepSeek/AG_NEWS points apart.
    custom_offsets = {'S1': (-2, 9), 'S2': (8, 6), 'S3': (-5, 9), 'S4': (6, -13),
                      'S6': (7, -13), 'S7': (-5, 9), 'S8': (7, -12), 'S9': (-5, 9)}
    for _, row in frontier.iterrows():
        label = names[row.id_a]
        dx, dy = custom_offsets.get(label, (6, 9))
        ax.annotate(label, (row.time_saving_pct, row.mean_f1_difference),
                    xytext=(dx, dy), textcoords='offset points', fontsize=8,
                    ha='left' if dx >= 0 else 'right', va='center', zorder=5,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': .4, 'alpha': .85})
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.set_xticks([-60, -40, -20, 0, 20, 40])
    ax.set_yticks([-.01, -.005, 0, .005, .01], ['−0.010', '−0.005', '0.000', '0.005', '0.010'])
    ax.set_xlabel('Total FL time saving (%)', labelpad=4)
    ax.set_ylabel(r'Mean $\Delta F1_R$', labelpad=3)
    ax.tick_params(length=3, pad=3)
    display_task = 'AG_NEWS' if task == 'AG News' else task
    display_teacher = 'Qwen' if teacher == 'Qwen_32B' else teacher
    ax.set_title(f'{display_task} · {display_teacher}', pad=8)
    save(fig, f'pareto_{stem}')


def legend():
    fig = plt.figure(figsize=(6.45, .76))
    cax = fig.add_axes([.025, .49, .40, .16])
    cb = fig.colorbar(ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation='horizontal')
    cb.set_ticks([-20, 0, 20, 40, 60])
    cb.ax.tick_params(labelsize=7.5, length=2, pad=2)
    cb.set_label('Token saving (%)', fontsize=8, labelpad=2)
    cb.outline.set_linewidth(.6)
    handles = [Line2D([], [], color='.25', marker=marker, linestyle='none', markersize=4.4, label=family)
               for family, marker in MARKERS.items()]
    handles += [Line2D([], [], color='.72', marker='o', linestyle='none', markersize=4.4, label='Not supported'),
                Line2D([], [], color='.2', linestyle='--', linewidth=.8, label='F1–time frontier')]
    fig.legend(handles=handles, loc='center left', bbox_to_anchor=(.475, .48), ncol=3,
               frameon=False, fontsize=7.5, handlelength=1.2, handletextpad=.45, columnspacing=1.0, labelspacing=.7)
    save(fig, 'pareto_shared_legend')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    joint, selected = (pd.read_csv(p) for p in SOURCES)
    assert len(joint) == 204 and len(selected) > 0
    selected['candidate_number'] = selected.candidate_id.str[1:].astype(int)
    for task, stem in [('FashionMNIST', 'statistical_evidence_fashionmnist'), ('AG News', 'statistical_evidence_ag_news')]:
        evidence(selected, task, stem)
    for task, teacher, stem in CONTEXTS:
        pareto(joint, selected, task, teacher, stem)
    legend()
    manifest = {
        'input_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in SOURCES},
        'n_comparisons': int(len(joint)), 'n_selected': int(len(selected)),
        'n_supported_context': int(boolean(joint.supported_in_context).sum()),
        'pareto_limits': {'time_saving_pct': XLIM, 'mean_f1_difference': YLIM, 'token_color_pct': [-20, 60]},
        'observed_ranges': {c: [float(joint[c].min()), float(joint[c].max())]
                            for c in ['time_saving_pct', 'mean_f1_difference', 'token_saving_pct']},
        'context_row_counts': {f'{task}/{teacher}': int((joint.task.eq(task) & joint.model_family.eq(teacher)).sum())
                               for task, teacher, _ in CONTEXTS},
        'effect_codes': CODES, 'effect_code_source': 'Vargha–Delaney A12 magnitude; descriptive, not a p-value',
        'frontier': 'Observed F1/time nondominance among context-supported configurations; all comparisons plotted.',
        'candidate_ids': selected[['candidate_id', 'model_family', 'task', 'label_a']].to_dict(orient='records'),
        'shape_mapping': MARKERS, 'pdf_files': sorted(p.name for p in OUT.glob('*.pdf')),
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'pdfs': manifest['pdf_files'], 'row_counts': manifest['context_row_counts'], 'output': str(OUT)}, indent=2))

if __name__ == '__main__':
    main()
