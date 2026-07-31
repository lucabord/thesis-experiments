# Experiments

Ogni esecuzione va salvata in una cartella dedicata con questo schema:

```text
experiments/
  EXP001_voting_10rounds_FashionMNIST_IID_2026-07-25/
    FLwithAP_performance_metrics.csv
    FLwithAP_adaptation_rationales.csv
    round_rationales/
      FLwithAP_adaptation_rationales_round1.txt
      FLwithAP_adaptation_rationales_round2.txt
      ...
```

Regole pratiche:
- una cartella per run
- un solo CSV aggregato per metriche
- un solo CSV aggregato per razionali
- i razionali round-by-round restano dentro `round_rationales/`