# Ricalcolo con D Debate a peso unitario — 15 novembre 2026

Sono stati sostituiti i 120 run D Debate con i dati conservati nel commit
`14c643c807cee4dd5dea2830d519ae5c8cf611f4`: 60 DeepSeek e 60 Qwen,
tre bande, due dataset e dieci semi. I due alberi delle campagne ripristinate
coincidono esattamente con gli alberi Git originali. Gli altri 2.100 run
restano invariati. Il commit dati analizzato è
`9a9b273e7cb0b49ba7b45c39ee41c0e5d46f0904`.

## Verifiche e calcoli

- 2.220 run validati dalla pipeline, zero anomalie.
- 222 summary verificati contro i CSV, 61.500 campi per-run e 5.712 medie.
- 2.040 coppie con profilo e F1 iniziale coincidenti.
- Intera esecuzione sequenziale del notebook, con protocollo invariato.
- 204 confronti primari, 22 configurazioni supportate nel contesto,
  nove selezionate su tre obiettivi, zero supportate globalmente.
- 14.310 confronti esaustivi per ciascun teacher, oltre alle altre analisi.
- Confronti D+I-D ricalcolati per Voting, Role e Debate.
- 408 intervalli BCa RQ2 ricalcolati e verificati indipendentemente,
  con sensibilità percentile e zero avvisi numerici nel bootstrap.
- 21 test statistici superati. Un test storico sulla soglia F1 era rimasto
  alla regola stretta: è stato corretto per verificare il confine inclusivo
  già usato dalla tesi, più il caso oltre soglia e i pareggi nei costi.
- 156 test complessivi superati nelle quattro verifiche dei branch del codice
  (38, 38, 40, 40). I due branch D usano peso 1 anche per Debate;
  i due branch D+I conservano la pesatura e aggiornano la documentazione.

Le dodici configurazioni con metriche primarie modificate sono esattamente
D Debate U10/U20/U30 nei quattro contesti. La selezione finale resta la stessa,
ma questo non sostituisce il ricalcolo: i nuovi dati aggiornano confronti,
distribuzioni, sensibilità e intervalli. `confronto_prima_dopo.csv` documenta
i cambiamenti. I manifest degli esperimenti conservano i commit originali e
gli eventuali `dirty=true`; non sono stati riscritti con il codice attuale.

## Grafici

Sono disponibili 189 grafici/pannelli unici, ciascuno in PNG, PDF e SVG:
16 immagini del capitolo 5 (incluse due legende) e 173 grafici dell'analisi
completa. Gli otto pannelli esplorativi di sensibilità hanno un'esportazione
vettoriale aggiuntiva verificata senza modificare gli hash dei dati primari.
I PDF sono aperti e renderizzati per il controllo; gli SVG sono esportazioni
native dei grafici. La legenda Pareto conserva il gradiente raster previsto
dall'esportazione originale, con gli altri elementi vettoriali.

## Uso e riproduzione

Aprire il notebook allegato in Colab ed eseguirlo dall'alto, con accesso alla
repository `lucabord/thesis-experiments` se richiesto. Il notebook è autonomo:
le definizioni sono incorporate nelle celle. I file in `tools/` sono snapshot
degli strumenti del workspace originale, conservati per tracciabilità.
`results/` contiene tutte le tabelle, i grafici e i report di validazione.
La guida del notebook descrive il protocollo e l'esecuzione locale.

Il testo LaTeX della tesi non è stato riscritto da questa operazione.
Le descrizioni che dicono che D e D+I coincidono in Debate vanno allineate
alla variante scelta prima di usare il testo in una nuova consegna.
