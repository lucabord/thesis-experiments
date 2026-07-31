# Thesis Experiments

Log e documentazione di tutti gli esperimenti della tesi magistrale su modelli surrogati per agenti LLM in AP4Fed.

## Struttura

```
experiments/                      ← dati grezzi e run salvate
experiments/EXP001_.../           ← una cartella per ogni esecuzione
experiments/EXP001_.../round_rationales/
docs/                             ← documentazione di ogni esperimento (Markdown)
```

## Naming convention

`EXP{NNN}_{strategia}_{rounds}rounds_{dataset}_{distribuzione}_{YYYY-MM-DD}`

Esempi:
- `EXP001_voting_10rounds_FashionMNIST_IID_2026-07-31`
- `EXP002_role_10rounds_FashionMNIST_nonIID_2026-08-1`

## Esperimenti

| ID | Strategia | Round | Dataset | Distr. | Data | Val F1 finale | Note |
|---|---|---|---|---|---|---|---|
| EXP001 | Voting | 10 | FashionMNIST | IID | 2026-07-31 | 0.8627 | Prima run, baseline |
