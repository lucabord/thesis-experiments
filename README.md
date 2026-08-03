# Thesis Experiments

Archivio versionato dei risultati e della documentazione degli esperimenti sui
surrogate per gli agenti LLM di AP4Fed.

Il codice che genera questi output si trova in
[`ap4fed-surrogate`](https://github.com/lucabord/ap4fed-surrogate). Questo
repository deve contenere risultati, configurazioni, log, audit e interpretazione;
non è il posto in cui sviluppare le strategie.

## Protocollo

Un esperimento completo comprende:

- un branch dedicato in `ap4fed-surrogate`;
- 10 run testo, ciascuna con 10 round FL e 5 client;
- 10 run immagini, ciascuna con 10 round FL e 5 client;
- output separato per ogni run;
- riepilogo e statistiche aggregate per ciascuna modalità;
- token input/output, timestamp e latenza per ogni chiamata agente;
- controllo finale prima del commit.

Cache, modelli o decisioni apprese non devono attraversare il confine tra run,
salvo diversa scelta sperimentale esplicitamente approvata e documentata.

## Struttura

```text
experiments/
└── <EXPERIMENT_ID>/
    ├── manifest.json
    ├── testo/
    │   ├── run_01/ ... run_10/
    │   └── average/summary.json
    └── immagine/
        ├── run_01/ ... run_10/
        └── average/summary.json
docs/
└── <EXPERIMENT_ID>.md
```

Ogni `run_XX` deve conservare almeno:

- `config.json`;
- `execution.log`;
- `FLwithAP_performance_metrics.csv`;
- `FLwithAP_agent_metrics.csv`;
- rationale e snapshot per round prodotti da AP4Fed.

## Naming

Usare un ID stabile e descrittivo:

```text
EXP{NNN}_{STRATEGIA}_{DESCRIZIONE}_{VERSIONE}
```

Esempi:

- `EXP001_BASELINE_VOTING_V1`
- `EXP002_C1_WITHIN_RUN_CACHE_V1`
- `EXP003_W1_DECISION_TREE_V1`

L'ID non deve chiamarsi `C1` se il codice eseguito non contiene la strategia C1.
Dataset, data e ambiente appartengono al manifest e alla documentazione, non
devono necessariamente rendere il nome ingestibile.

## Indice esperimenti

| ID | Modalità | Configurazione effettiva | Run | Stato audit | Documento |
|---|---|---|---:|---|---|
| `EXP001_REPLICATE_SETUP_V3` | testo + immagini | baseline HF DeepSeek, few-shot, voting | 10 + 10 | completato strutturalmente; manifest interno conserva il vecchio ID C1 | [audit](docs/EXP001_REPLICATE_SETUP_V3.md) |
|  


## Commit

Stageare soltanto l'esperimento e la relativa documentazione:

```bash
git status
git add experiments/<EXPERIMENT_ID> docs/<EXPERIMENT_ID>.md README.md
git diff --cached --stat
git commit -m "<EXPERIMENT_ID>: add text and image results"
```