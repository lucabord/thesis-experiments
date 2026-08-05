# Thesis Experiments

Repository dei risultati sperimentali della tesi su AP4Fed.

Il codice che genera questi output sta in `ap4fed-surrogate`; questo repository
contiene solo artefatti di esperimento: configurazioni, log, CSV, manifest e
summary aggregati.

## Esperimento di riferimento

L'esperimento da usare come riferimento attuale e:

| ID | Modalita | Configurazione | Run | Stato |
|---|---|---|---:|---|
| `EXP003_MIXED_V6` | testo + immagine | DeepSeek R1 Distill Llama 8B, voting, mixed IID/non-IID, `max_output_tokens=4096` | 5 + 5 | success |

Percorso:

```text
experiments/EXP003_MIXED_V6/
```

Risultati medi:

| Modalita | Dataset | Val accuracy | Val F1 | Retry medi | Troncamenti medi |
|---|---|---:|---:|---:|---:|
| `testo` | AGNEWS | 0.7083 | 0.6523 | 0.4 | 0.2 |
| `immagine` | FashionMNIST | 0.5133 | 0.4221 | 0.0 | 0.0 |

## Struttura

```text
experiments/<EXPERIMENT_ID>/
├── manifest.json
├── testo/
│   ├── run_01/
│   ├── ...
│   └── average/summary.json
└── immagine/
    ├── run_01/
    ├── ...
    └── average/summary.json
```

Ogni `run_XX` contiene almeno:

- `config.json`
- `execution.log`
- `FLwithAP_performance_metrics.csv`
- `FLwithAP_agent_metrics.csv`
- rationale e output per round prodotti da AP4Fed

## Controlli rapidi

```bash
cd ~/TESI/thesis-experiments
jq . experiments/EXP003_MIXED_V6/manifest.json
jq . experiments/EXP003_MIXED_V6/testo/average/summary.json
jq . experiments/EXP003_MIXED_V6/immagine/average/summary.json
find experiments/EXP003_MIXED_V6 -type f -name 'FLwithAP_agent_metrics.csv' | wc -l
find experiments/EXP003_MIXED_V6 -type f -name 'FLwithAP_performance_metrics_round10.csv' | wc -l
```

Valori attesi:

- `manifest.json` con `status: "success"`
- 10 file `FLwithAP_agent_metrics.csv`
- 10 file `FLwithAP_performance_metrics_round10.csv`
- 5 run per `testo`
- 5 run per `immagine`

## Note

`EXP001_REPLICATE_SETUP_V3` ed `EXP002_MIXED_V5B` restano archiviati per audit e
confronto storico, ma non sono l'esperimento di riferimento attuale.
