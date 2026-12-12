
# ATLAS — WINCARE

Progetto per il corso di Text Mining,
Università degli Studi di Napoli Federico II — DIETI.

## Traccia 3 — Chiedere ai dati in italiano

ATLAS è un assistente conversazionale locale per la
consultazione aggregata del dataset clinico WINCARE.

Il sistema integra:

- Qwen3 4B Instruct tramite Ollama;
- Text-to-SQL con SQLite;
- RAG con BM25, BGE-M3 e Reciprocal Rank Fusion;
- un agente di instradamento delle domande;
- controlli di privacy;
- un'interfaccia Streamlit.

Il codice si trova nella cartella [ChatBot](ChatBot).

## Risultati sperimentali

| Metrica | Risultato |
|---|---:|
| Execution accuracy iniziale | 76,7% |
| Execution accuracy dopo l'ottimizzazione | 91,7% |
| Routing accuracy SQL finale | 100% |
| Rifiuti corretti | 15/15 |
| Precision@50 RAG | 88,87% |
| Execution accuracy sul sottoinsieme test | 89,3% |

L'ottimizzazione e il sottoinsieme di test usano le stesse
60 domande: il sottoinsieme di test cambia i pazienti,
non le domande. I dettagli sono nella relazione tecnica.

## Documentazione

- [Installazione e utilizzo](ChatBot/README.md)
- [Relazione tecnica](ChatBot/RELAZIONE.md)
- [Relazione finale (PDF)](Relazione_ATLAS_WINCARE.pdf)

Il dataset clinico non è incluso nel repository.
L'elaborazione dei dati avviene localmente.
