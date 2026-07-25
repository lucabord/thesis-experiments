# EXP001 — Voting-Based, 10 round, FashionMNIST IID — 2026-07-25

## Configurazione

| Parametro | Valore |
|---|---|
| Strategia agenti | Voting-Based |
| LLM | DeepSeek-r1:8b (via Ollama locale) |
| Dataset | FashionMNIST |
| Distribuzione dati | IID |
| Modello locale | CNN 16k |
| Numero client | 5 (3 high-spec cpu=5, 2 low-spec cpu=3) |
| Round | 10 |
| Epochs per round | 1 |
| Hardware | Apple M5, 24 GB RAM |

## Risultati per round

| Round | Val F1 | Agent Time (s) | Pattern attivi (CS, CC, MC, MCV, MTM, HDH) |
|---|---|---|---|
| 1 | 0.7842 | 74.4 | OFF, OFF, OFF, OFF, OFF, OFF |
| 2 | 0.8175 | 135.2 | **CS=ON**, OFF, OFF, OFF, OFF, OFF |
| 3 | 0.8262 | 68.6 | **CS=ON**, OFF, OFF, OFF, OFF, **HDH=ON** |
| 4 | 0.8321 | 250.1 | **CS=ON**, OFF, OFF, OFF, OFF, OFF |
| 5 | 0.8428 | 108.1 | **CS=ON**, OFF, OFF, OFF, OFF, **HDH=ON** |
| 6 | 0.8496 | 558.6 | **CS=ON**, OFF, OFF, OFF, OFF, OFF |
| 7 | 0.8563 | 194.8 | OFF, OFF, OFF, OFF, OFF, OFF |
| 8 | 0.8547 | 51.6 | OFF, OFF, OFF, OFF, OFF, **HDH=ON** |
| 9 | 0.8645 | 66.5 | **CS=ON**, OFF, OFF, OFF, OFF, OFF |
| 10 | 0.8627 | 0.0 | OFF, OFF, OFF, OFF, OFF, **HDH=ON** |

Legenda pattern: CS=Client Selector, CC=Client Cluster, MC=Message Compressor, MCV=Model Co-Versioning, MTM=Multi-Task Model Trainer, HDH=Heterogeneous Data Handler

## Statistiche aggregate

- Val F1 finale (round 10): **0.8627**
- Val F1 iniziale (round 1): **0.7842**
- Miglioramento: +0.0785 (+10.0%)
- Agent Time medio per round: **150.8s** (alta varianza — range 0-558s)
- Pattern più attivato: **Client Selector** (6/10 round), **HDH** (4/10 round)
- MC non mai attivato in questo esperimento

## Osservazioni

- L'LLM attiva preferibilmente il Client Selector già dal round 2, probabilmente per escludere i client low-spec (cpu=3).
- Il tempo di reasoning LLM è molto variabile (min 51s, max 558s) — questo è il principale bottleneck che il surrogato dovrà eliminare.
- Val F1 cresce monotonicamente tranne un leggero calo al round 10 (0.8627 < 0.8645), normale varianza.
- Round 10: Agent Time=0.0s anomalo — probabilmente il LLM non è stato chiamato o il log non è stato salvato.

## File dati

- `experiments/EXP001_voting_10rounds_FashionMNIST_IID_2026-07-25/FLwithAP_performance_metrics.csv`
- `experiments/EXP001_voting_10rounds_FashionMNIST_IID_2026-07-25/FLwithAP_adaptation_rationales.csv`
- `experiments/EXP001_voting_10rounds_FashionMNIST_IID_2026-07-25/round_rationales/` — rationale testuale LLM per ogni round

## Uso nella tesi

Questo esperimento costituisce il **primo dataset reale** per addestrare i modelli surrogati. Con 10 round × 5 client = 50 osservazioni — insufficiente per training diretto. Sarà necessario raccogliere più run (almeno 5-10 repliche) prima di addestrare il surrogato.
