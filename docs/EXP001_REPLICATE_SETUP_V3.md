# EXP001_REPLICATE_SETUP_V3 - audit dell'esperimento

## Esito sintetico

La campagna è **completa dal punto di vista strutturale**: contiene 10 run testo
e 10 run immagini, tutte con 10 round FL, configurazioni, log, metriche FL,
telemetria agente e summary.


## Provenienza disponibile

| Campo | Valore |
|---|---|
| Cartella attuale | `EXP001_REPLICATE_SETUP_V3` |
| Experiment ID interno | `EXP001_C1_REPLICATE_SETUP_V3` |
| Inizio | `2026-07-31T19:53:29.929168+00:00` |
| Fine | `2026-08-01T15:06:50.226988+00:00` |
| Modalità | `testo`, `immagine` |
| Run per modalità | 10 |
| Resume | 5 riprese registrate |
| Manifest | `status: success` |



## Configurazione effettiva

| Parametro | Testo | Immagini |
|---|---|---|
| Round FL | 10 | 10 |
| Client totali/per round | 5 / 5 | 5 / 5 |
| Strategia | voting | voting |
| LLM | DeepSeek-R1-Distill-Llama-8B via HF | stesso |
| Dataset | AG News | FashionMNIST |
| Modello locale | MLP | CNN 16k |
| Distribuzione | IID | IID |
| Epoch per round | 1 | 1 |
| Pattern iniziali | tutti OFF, tranne registry | uguale |

Le decisioni sono prodotte da tre agenti few-shot e un coordinator voting per i
round 1 ... 9: 36 chiamate per run. Il round 10 non richiede una decisione per
un round successivo.

## Controlli strutturali eseguiti

- 10 cartelle run per testo e 10 per immagini;
- 20 file `config.json`;
- 20 `execution.log`;
- 20 `FLwithAP_performance_metrics.csv`;
- 20 `FLwithAP_agent_metrics.csv`;
- round 1 ... 10 e una riga riepilogativa con Val F1 per round in ogni run;
- 36 chiamate agente in ogni run;
- timestamp ISO ordinati e latenza coerente con start/end nelle 720 righe;
- `Prompt Tokens + Completion Tokens = Total Tokens` in tutte le righe;
- `Experiment ID` e `Run ID` coerenti.

## Risultati FL ricavati dai CSV

Le statistiche seguenti sono state ricalcolate dalle righe round-level dei 20
CSV. La deviazione standard è campionaria (`n = 10`).

| Metrica | Testo | Immagini |
|---|---:|---:|
| Val F1 finale medio | 0.91049 | 0.86623 |
| Deviazione standard Val F1 finale | 0.000729 | 0.004303 |
| Min - max Val F1 finale | 0.9095 - 0.9118 | 0.8548 - 0.8700 |
| Somma `Total Time of FL Round` media/run | 1043.306 s | 1521.424 s |
| Deviazione standard tempo FL | 46.698 s | 76.590 s |
| Somma `Agent Time (s)` media/run | 264.375 s | 261.877 s |

`immagine/run_07` ha Val F1 finale `0.8548`, sensibilmente più basso delle altre
run e merita un controllo specifico di seed, client selezionati e log.

## Telemetria LLM

| Metrica media per run | Testo | Immagini |
|---|---:|---:|
| Chiamate | 36.0 | 36.0 |
| Chiamate riuscite | 32.8 | 33.4 |
| Chiamate fallite | 3.2 | 2.6 |
| Prompt token | 117207.7 | 119513.4 |
| Completion token | 23416.9 | 23938.3 |
| Token totali | 140624.6 | 143451.7 |
| Latenza registrata | 166.019 s | 171.810 s |
| Retry | 11.2 | 10.9 |

Dettaglio failure:

- testo: 32/360 chiamate fallite (8.89%), presenti in tutte le 10 run;
- immagini: 26/360 (7.22%), presenti in 9 run su 10;
- totale: 58/720 (8.06%);
- causa nei log: sempre `HF API response missing content`;
- ruolo: 43 failure coordinator, 15 failure agent;
- fallback coordinator: `Majority kept`.

Le righe fallite hanno costi nulli o incompleti perché l'eccezione viene
sollevata prima che i metadata della risposta vengano restituiti al recorder.
Token e latenza aggregate sono quindi probabilmente sottostimati. Anche la
somma `Agent Time (s)` nei CSV FL è circa 90-98 secondi/run superiore alla
somma delle latenze in `FLwithAP_agent_metrics.csv`; le due metriche hanno scope
diversi o non includono gli stessi retry/backoff. La definizione deve essere
resa univoca prima dei confronti di overhead.

`Agent ID` è vuoto in tutte le 720 righe, nonostante la colonna sia presente.
Non è possibile distinguere i tre voter dalla telemetria senza ricostruirne
l'ordine.

## Decisioni sui pattern

Stati registrati nelle 100 righe round-level di ciascuna modalità:

| Stato | Testo | Immagini |
|---|---:|---:|
| tutti i pattern OFF | 30 | 28 |
| solo Client Selector ON | 70 | 71 |
| Client Selector + Message Compressor ON | 0 | 1 |

Il comportamento è quasi interamente una scelta ON/OFF del Client Selector. Non
esiste una decisione surrogate da confrontare con la baseline, quindi non è
calcolabile il `decision agreement`, una delle metriche centrali della tesi.

