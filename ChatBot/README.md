
# ATLAS — WINCARE

Assistente locale per l'interrogazione in linguaggio
naturale del dataset clinico WINCARE.

## Architettura

Il sistema utilizza Qwen3 4B Instruct per instradare
le domande verso tre percorsi:

- SQL: interrogazioni aggregate dei dati strutturati.
- RAG: ricerca di concetti nelle note cliniche.
- Rifiuto: richieste non supportate o non autorizzate.

Nel percorso SQL, il modello genera un piano JSON
validato mediante Pydantic. Il piano viene convertito
in una query SQL parametrizzata ed eseguito su SQLite.

Nel percorso RAG, la ricerca combina BM25 e BGE-M3
mediante Reciprocal Rank Fusion. Le evidenze recuperate
vengono aggregate prima della generazione della risposta.

## Requisiti

- Python 3.12
- Ollama
- Dataset WINCARE fornito per il progetto
- Modello Qwen3 4B Instruct
- Modello BAAI/bge-m3

Gli esperimenti sono stati eseguiti su Windows 11,
utilizzando la CPU per il modello di embedding.

## Installazione

Clonare il repository e selezionare il branch wincare:

```powershell
git clone -b wincare https://github.com/MrD0me/ChatBot-Text-Mining.git
cd ChatBot-Text-Mining/ChatBot_semplice
```

Creare l'ambiente virtuale e installare le dipendenze:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Il file requirements-lock.txt contiene le versioni
complete delle dipendenze dell'ambiente sperimentale.

Scaricare il modello generativo tramite Ollama:

```powershell
ollama pull qwen3:4b-instruct
```

Scaricare il modello di embedding:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
```

I download iniziali richiedono una connessione Internet.
Durante l'interrogazione dei dati vengono utilizzati
esclusivamente i modelli locali.

## Preparazione del dataset

Creare la cartella data e inserirvi il file:

```text
data/wincare_visite_anonym.csv
```

Generare il database SQLite:

```powershell
.\.venv\Scripts\python.exe -c "from rag.dataset import crea_database; print(crea_database())"
```

Il dataset e il database devono rimanere locali
e non devono essere pubblicati nel repository.

## Avvio

Assicurarsi che Ollama sia attivo.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

L'interfaccia è disponibile all'indirizzo:

http://127.0.0.1:8501

La prima richiesta RAG comporta la costruzione
dell'indice. Le richieste successive riutilizzano
l'indice mantenuto in memoria.

## Esempi di domande

- Quanti pazienti sono ipertesi?
- Quanti pazienti sono stati visitati nel 2020?
- Qual è la pressione sistolica media nelle visite con diabete?
- Quanti pazienti diabetici ci sono per sesso?
- Quali concetti ricorrono nelle note che menzionano il dolore toracico?

## Struttura del progetto

```text
ChatBot_semplice/
├── app.py
├── benchmark.py
├── eval.py
├── eval_rag.py
├── eval_split.py
├── requirements.txt
├── requirements-lock.txt
├── rag/
│   ├── agent.py
│   ├── config.py
│   ├── dataset.py
│   ├── llm.py
│   ├── note.py
│   ├── note_chat.py
│   ├── note_index.py
│   ├── note_search.py
│   ├── privacy.py
│   ├── split.py
│   ├── sql.py
│   ├── text_to_sql.py
│   └── wincare.py
└── tests/
```

## Privacy

Il sistema implementa:

- accesso al database in sola lettura;
- operazioni SQL limitate e parametrizzate;
- restituzione di risultati aggregati;
- soglia minima di 10 pazienti distinti;
- controllo delle differenze tra coorti SQL;
- vocabolario clinico controllato per le note;
- elaborazione locale tramite Ollama.

Le note originali e gli identificativi dei pazienti
non vengono trasmessi al modello generativo.

## Valutazione

Il benchmark SQL contiene 60 domande distribuite
su tre livelli di difficoltà e 15 domande non risolvibili.

```powershell
.\.venv\Scripts\python.exe benchmark.py
.\.venv\Scripts\python.exe eval.py
```

Valutazione RAG:

```powershell
.\.venv\Scripts\python.exe eval_rag.py
```

Separazione e valutazione per paziente:

```powershell
.\.venv\Scripts\python.exe -m rag.split
.\.venv\Scripts\python.exe eval_split.py
.\.venv\Scripts\python.exe eval_rag.py --split
```

Test automatici:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Riproducibilità

Ambiente sperimentale:

- Python: 3.12.10
- SQLite: 3.49.1
- Ollama: 0.40.19
- Modello: qwen3:4b-instruct
- ID modello Ollama: 0edcdef34593
- Embedding: BAAI/bge-m3
- Revisione BGE-M3: 5617a9f61b028005a4858fdac845db406aefb181
- Seed: 42
- Temperatura: 0
- Split per paziente: 80/20
- RRF k: 60
- Peso semantico: 0,8
- Peso lessicale: 0,2
- Top-k RAG: 50 pazienti distinti

Le revisioni dei modelli sopra indicate corrispondono
a quelle utilizzate negli esperimenti. I comandi di
download utilizzano le versioni disponibili al momento
dell'installazione: occorre verificarne la corrispondenza.

## Limiti

Il Text-to-SQL supporta un insieme circoscritto
di operazioni, filtri e raggruppamenti.

La rappresentazione delle note mediante vocabolario
controllato comporta una perdita di contesto semantico.
Le risposte RAG descrivono menzioni testuali e non
diagnosi cliniche confermate.

I controlli sulle coorti sono conservativi e non
garantiscono una protezione completa contro inferenze
ottenute combinando più interrogazioni o sessioni.

La valutazione dopo l'ottimizzazione utilizza lo stesso
benchmark della valutazione iniziale. La separazione
per paziente è stata introdotta dopo lo sviluppo e
non costituisce pertanto un test completamente indipendente.
