# Notebook FLASH — D Debate a peso unitario

Revisione: 15 novembre 2026.

Notebook corrente: `Tesi_Analisi_Dati_meeting_distillation_cache_Qwen32_comparison_completo_revisionato.ipynb`.
Risultati: `statistical_analysis_2026-11-15_debate_unitario/`.

## Dati e pesi

Le 120 esecuzioni D Debate (60 DeepSeek e 60 Qwen, bande U10/U20/U30,
entrambi i dataset, dieci semi) sono ripristinate dal commit risultati
`14c643c807cee4dd5dea2830d519ae5c8cf611f4`. D usa peso unitario con Voting,
Role e Debate; D+I usa quota di maggioranza, confidenza specialistica e
turno del consenso rispettivamente. Entrambi escludono gli esempi Debate
senza consenso unanime. Role modifica anche il prompt del teacher.
Il dataset comprende 2.220 esecuzioni; i restanti 2.100 run sono invariati.
I manifest conservano i commit originali degli esperimenti e gli eventuali
indicatori `dirty`: non vengono riscritti con il codice corrente.

## Protocollo

Il protocollo statistico resta quello della versione del 6 novembre:
una run completa e una osservazione, dieci coppie per configurazione,
204 confronti FLASH–Original e 2.040 esiti appaiati. Il successo congiunto
richiede perdita F1 al massimo 0,01 (uguaglianza inclusa), tempo FL strettamente
inferiore e token strettamente inferiori nella stessa coppia. Si usa il
binomiale esatto unilaterale, Holm sulle 51 configurazioni per contesto e
anche il controllo globale sui 204 confronti. La selezione e descrittiva
su tre obiettivi fra i candidati supportati, senza superiorita fra meccanismi.

La rianalisi restituisce 22 configurazioni supportate nel contesto e nove
non dominate; nessuna supera la correzione globale. I confronti D+I–D
sono ricalcolati anche per Debate, ora con formulazioni distinte.
Gli effetti A12 e i confronti temporali supplementari restano quelli
specificati nel notebook, con le rispettive famiglie di correzione.

RQ2 ricampiona esecuzioni complete per ciascuna delle 204 configurazioni:
408 intervalli BCa individuali al 95%, 20.000 ricampionamenti, seme 42,
intervalli percentile come sensibilita. Nessun budget di accettabilita o
nuovo test di overhead viene introdotto.

## Esecuzione

Il notebook e autonomo per Colab e legge `lucabord/thesis-experiments`.
In locale usa l'override `THESIS_EXPERIMENTS_DIR`. Per la verifica completa:

```sh
THESIS_ANALYSIS_OUTPUT_DIR=/Users/lucab/Desktop/TESI/statistical_analysis_2026-11-15_debate_unitario ap4fed-surrogate/.venv/bin/python tools/validate_complete_notebook.py
```

Il validatore controlla la completezza degli abbinamenti, i risultati primari,
gli effetti, i manifest delle figure e tutti gli intervalli RQ2. Una nuova
analisi con dati diversi richiede una cartella di output nuova; rieseguire sulla
stessa cartella verifica che gli hash dei dati primari restino invariati.

Non usare i vecchi builder per sovrascrivere il notebook corrente:
contengono descrizioni e layout di revisioni storiche.

## Figure e archivi

Tutti i grafici dell'analisi sono esportati in PNG, PDF e SVG.
Le 16 immagini del capitolo 5 sono in `publication_figures/` e `rq2/figures/`,
con i PDF raccolti anche in `thesis_images/`. La cartella Desktop
`Figure_Capitolo_5` contiene le figure aggiornate e tutti i grafici aggiuntivi;
la raccolta precedente viene conservata in un archivio separato sul Desktop.
Il notebook precedente e gli inventari di modifica sono in
`output/aggiornamento_debate_unitario_2026-11-15/`.
