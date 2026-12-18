# FLASH — Experiments and analysis

This repository contains the experiment data and analysis notebook for the Bordin–Menegale master's thesis on **FLASH**: reducing the cost of LLM agents in Federated Learning by serving some decisions locally.

The code is in [ap4fed-surrogate](https://github.com/lucabord/ap4fed-surrogate), which extends [AP4Fed](https://github.com/IvanComp/AP4Fed). This repository stores the recorded runs used in the thesis. You can analyse them without running the experiments again.

## Open the analysis

[**Open FLASH_Analysis.ipynb in Google Colab**](https://colab.research.google.com/github/lucabord/thesis-experiments/blob/main/FLASH_Analysis.ipynb)

1. Open the link and connect to a standard Python runtime. A GPU is not needed for this analysis.
2. Select **Runtime → Run all**. The first cells install any missing analysis libraries and download the data from this public repository.
3. Read the tables and figures in the notebook. The last section collects the final thesis results.

No GitHub token, Hugging Face token, Docker installation or local experiment code is needed. The notebook reads recorded results; it does not train FL models or call an LLM.

The saved notebook includes previews of the final overview and RQ2 figures. Other outputs are cleared to keep the file small; running the cells regenerates the full analysis, including the exploratory plots.

You can also [view or download the notebook on GitHub](FLASH_Analysis.ipynb).

## What was evaluated

FLASH tries to provide the agents' next decision using a local mechanism. If that mechanism is not ready or confident enough, the agents decide instead.

| Mechanism | Short description |
|---|---|
| **C1** | Reuse an agent decision from a nearby stored state, with adaptive feature weights. |
| **C2** | Retrieve a decision per pattern using features based on the Expert-Driven rules. |
| **D** | Learn one logistic regression per pattern from agent decisions, using unit example weights. |
| **D+I** | Use the same student models with example weights derived from the agents' confidence signals. |

The campaign includes:

- **Two tasks:** FashionMNIST image classification and AG_NEWS text classification.
- **Two LLMs:** DeepSeek-R1-Distill-Llama-8B and Qwen3-32B.
- **Three coordination strategies:** voting, role-based and debate-based.
- **References:** Original agent decisions without FLASH, plus Never, Random and Expert-Driven without LLMs.
- **Ten runs per configuration**, each with five clients, ten FL rounds and a fixed seed from 1 to 10.

There are **2,220 runs**: 60 non-agentic baseline runs, 120 Original runs and 2,040 FLASH runs. FLASH has 51 configurations per task–LLM context, giving 204 comparisons with their corresponding Original references.

## Repository layout

```text
.
├── FLASH_Analysis.ipynb
├── README.md
└── experiments/
    ├── EXP_BASELINES/
    │   └── EXP_BASELINES_NO_LLM/
    ├── DeepSeek/
    │   ├── EXP_BASELINES_LLM/
    │   ├── EXP_CACHING/
    │   └── EXP_DISTILLATION/
    └── Qwen_32B/
        ├── EXP_BASELINES_LLM/
        ├── EXP_CACHING/
        └── EXP_DISTILLATION/
```

Campaign folders contain a `manifest.json` and task folders named `testo` (AG_NEWS) and `immagine` (FashionMNIST). Each task has individual `run_XX/` folders and an `average/` folder. Some older campaign paths include an extra nested directory; the notebook handles these paths and avoids loading duplicate baseline files.

The main files are:

| File | What it records |
|---|---|
| `manifest.json` | Campaign status, source branch and commit, LLM/provider settings and mechanism parameters. |
| `run_XX/config.json` | Effective configuration for that run. |
| `FLwithAP_performance_metrics.csv` | Recorded FL metrics by round. |
| `FLwithAP_agent_metrics.csv` | Agent calls, tokens, latency and failures, where applicable. |
| `FLwithAP_caching_decisions.csv` | Cache queries, handoffs, fallbacks and local timing. |
| `FLwithAP_distillation_decisions.csv` | Student/teacher decisions, readiness, fallbacks and local timing. |
| `average/summary.json` | Summaries across completed runs. |

Use the manifest and each run's configuration to identify the settings used for a result. Some manifests record a modified working tree (`dirty: true`); the recorded commit alone does not capture those uncommitted changes. These original records are preserved.

## Run the notebook locally

Clone the repository and create a Python environment:

```bash
git clone https://github.com/lucabord/thesis-experiments.git
cd thesis-experiments
python3 -m venv .venv
source .venv/bin/activate
python -m pip install notebook numpy pandas scipy statsmodels matplotlib seaborn openpyxl
python -m notebook FLASH_Analysis.ipynb
```

Run the cells in order. From the repository directory, the notebook uses the existing `experiments/` folder without cloning it again. It also recognises a nearby checkout. To choose another copy explicitly, set `THESIS_EXPERIMENTS_DIR` to the repository or its `experiments/` directory before opening Jupyter.

## Results and how to read them

The notebook writes generated CSVs, figures and metadata to `statistical_analysis_2026-12-18_finale/` in its working directory. Set `THESIS_ANALYSIS_OUTPUT_DIR` to change this location. Generated files stay outside `experiments/` and are not read as new experimental data.

Useful sections and outputs:

| Notebook section | What to look for |
|---|---|
| **4.6 — RQ1** | All 204 FLASH–Original comparisons and their seed-matched outcomes. |
| **4.8 — RQ2** | Local overhead estimates and 408 pointwise bootstrap intervals. |
| **5.3** | RQ2 figure panels and shared legend. |
| **5.5** | The four-panel overview and final tables for all 22 context-supported configurations. |

`final_thesis/` contains the overview and final table CSVs, including all 204 gate-sensitivity rows. `thesis_images/` collects the ten PDF assets used in the final Evaluation chapter: the overview, eight RQ2 panels and their shared legend. Earlier Pareto/evidence plots and additional tests remain available as exploratory outputs; they are not the selection procedure or additional evidence used in the final thesis.

For RQ1, a seed-matched pair counts as a joint success when the final F1 loss is at most 0.01 and both total FL time and token consumption are lower than Original. The exact paired binomial test is corrected with Holm over all 51 comparisons in each task–LLM context, and also over all 204 comparisons together. **22 configurations pass within their contexts; none passes the global correction.** The final tables report all 22, without a shortlist or ranking.

F1 is the sample-weighted mean of participating clients' local macro F1 scores at the last round, rather than a direct evaluation of the aggregated global model. Percentage cost savings use ratios of ten-run means. RQ2 resamples complete runs, using 20,000 resamples and seed 42 for pointwise 95% BCa intervals. The overhead percentage is computed per run before averaging. Overhead is already included in total FL time, and the caching and distillation timers cover different operations.

The data-source record written during execution identifies the checkout commit and input file counts. To repeat the analysis later with the same inputs, keep that commit reference.

## Run new experiments

See [ap4fed-surrogate](https://github.com/lucabord/ap4fed-surrogate) for the implementations, campaign branches and execution instructions. New experiments need Docker and, for the LLM strategies, access to the configured remote inference service. Analysing this archive needs neither.
