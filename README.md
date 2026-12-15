
# ATLAS — WINCARE

Progetto per il corso di Text Mining,
Università degli Studi di Napoli Federico II — DIETI.

## Traccia 3 — Chiedere ai dati in italiano

ATLAS è un assistente conversazionale locale per la
consultazione aggregata del dataset clinico WINCARE.

Il sistema integra:

- Qwen3 4B Instruct tramite Ollama;
- Text-to-SQL con SQLite;
- RAG con database vettoriale ChromaDB, BGE-M3, BM25
  e Reciprocal Rank Fusion, con risposte citate;
- un agente di instradamento delle domande;
- controlli di privacy;
- un'interfaccia Streamlit.

Il codice si trova nella cartella [ChatBot](ChatBot).

## Risultati sperimentali

| Metrica | Risultato |
|---|---:|
| Execution accuracy iniziale (piano JSON, 60 domande) | 76,7% |
| Execution accuracy con piano JSON (60 domande) | 98,3% |
| Execution accuracy finale (query del modello, 72 domande) | 100,0% |
| Routing accuracy SQL finale | 100,0% |
| Rifiuti corretti | 15/15 |
| Precision@8 RAG (ibrida 0,5/0,5) | 96,88% |
| Execution accuracy sul sottoinsieme test (68 domande) | 100,0% |

Nella versione finale il modello scrive la query SQL,
che il codice controlla prima di eseguirla; la prima
versione faceva compilare al modello un piano JSON.
Le 72 domande comprendono 12 domande su operazioni che
il piano non supportava (soglie, percentuali, sesso,
intervalli di anni). L'ottimizzazione e il sottoinsieme
di test usano le stesse domande: il sottoinsieme di test
cambia i pazienti, non le domande. I dettagli sono nella
relazione tecnica.

## Documentazione

- [Installazione e utilizzo](ChatBot/README.md)
- [Relazione tecnica](ChatBot/RELAZIONE.md)
- [Relazione finale (PDF)](Relazione_ATLAS_WINCARE.pdf)

Il dataset clinico non è incluso nel repository.
L'elaborazione dei dati avviene localmente.
