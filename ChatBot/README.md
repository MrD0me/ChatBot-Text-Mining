
# ATLAS — WINCARE

Assistente locale per l'interrogazione in linguaggio
naturale del dataset clinico WINCARE.

## Architettura

Il sistema utilizza Qwen3 4B Instruct per instradare
le domande verso tre percorsi:

- SQL: interrogazioni aggregate dei dati strutturati.
- RAG: ricerca di concetti nelle note cliniche.
- Rifiuto: richieste non supportate o non autorizzate.

Nel percorso SQL, il modello scrive una query SQL.
Prima dell'esecuzione, Python la controlla con sqlglot
(solo risultati aggregati sulla tabella visite) e le
aggiunge la soglia di 10 pazienti; la query viene poi
eseguita su SQLite in sola lettura.

Nel percorso RAG, la ricerca combina BM25 e BGE-M3
mediante Reciprocal Rank Fusion. Le evidenze recuperate
vengono aggregate prima della generazione della risposta.

## Domande supportate

### Dati strutturati (SQL)

Il modello traduce la domanda in una query SQL sulla
tabella visite. Sono ammesse:

- conteggi di pazienti distinti e di visite;
- medie, minimi, massimi, somme e percentuali sulle
  colonne numeriche (età alla visita, pressione, frequenza
  cardiaca, peso, altezza, BMI, esami del sangue, frazione
  di eiezione, IMT carotideo, numero di classi di farmaci);
- filtri su diagnosi, classi di farmaci e cambio di terapia,
  soglie sui valori numerici (per esempio "LDL sopra 160"),
  sesso, anni e intervalli di anni, uniti in AND oppure OR;
- raggruppamenti per anno, sesso o altre colonne.

La query viene respinta se non è una sola SELECT sulla
tabella visite, se usa join, sottoquery o funzioni non
ammesse, se restituisce valori non aggregati o se usa
id_paziente fuori da COUNT. Le query eseguite si possono
mostrare sotto le risposte dalla finestra "?"
(interruttore "Mostra la query SQL sotto le risposte").

### Note cliniche (RAG)

Il percorso RAG risponde a domande su uno dei 23 concetti
del vocabolario controllato (per esempio dispnea, edemi,
dolore toracico, ecg, dieta) e riporta gli altri concetti
che compaiono nelle stesse note.

Le note non vengono mostrate né riassunte: la risposta
elenca soltanto concetti presenti nelle note recuperate
di almeno 10 pazienti distinti.

### Messaggi di risposta

| Messaggio | Significato |
|---|---|
| Non sono disponibili informazioni sufficienti per rispondere. | Domanda rifiutata dall'agente o per cui il modello non trova una query. |
| Non posso rispondere: sono consentiti soltanto risultati aggregati sulle visite. | Query respinta dal controllo. |
| Non posso fornire il risultato: riguarderebbe meno di 10 pazienti. | Risultato nascosto dalla soglia di 10 pazienti distinti. |
| Non sono disponibili evidenze sufficienti. | Concetto RAG presente nelle note di meno di 10 pazienti tra quelli recuperati. |
| Impossibile elaborare la richiesta. | Errore tecnico (Ollama non raggiungibile, risposta del modello non valida, database mancante). |

## Requisiti

- Python 3.12
- Ollama
- Dataset WINCARE fornito per il progetto
- Modello Qwen3 4B Instruct
- Modello BAAI/bge-m3

Gli esperimenti sono stati eseguiti su Windows 11,
utilizzando la CPU per il modello di embedding.

## Installazione

Clonare il repository ed entrare nella cartella
del chatbot:

```powershell
git clone https://github.com/MrD0me/ChatBot-Text-Mining.git
cd ChatBot-Text-Mining/ChatBot
```

La versione aggiornata si trova sul branch main.
Il branch wincare contiene una versione precedente,
con il codice nella cartella ChatBot_semplice.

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
esclusivamente i modelli locali: l'indice RAG carica
BGE-M3 soltanto dalla cache locale.

## Preparazione del dataset

Creare la cartella data dentro ChatBot e inserirvi il file:

```text
data/wincare_visite_anonym.csv
```

Generare il database SQLite:

```powershell
.\.venv\Scripts\python.exe -c "from atlas.dataset import crea_database; print(crea_database())"
```

Il dataset e il database devono rimanere locali
e non devono essere pubblicati nel repository.
La cartella data è esclusa tramite .gitignore.

## Avvio

Assicurarsi che Ollama sia attivo.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

L'interfaccia è disponibile all'indirizzo:

http://127.0.0.1:8501

Il file .streamlit/config.toml limita il server
all'indirizzo locale 127.0.0.1.

La prima richiesta RAG di ogni sessione del browser
comporta la costruzione dell'indice. Le richieste
successive della stessa sessione riutilizzano l'indice
mantenuto in memoria; ricaricando la pagina l'indice
viene ricostruito.

## Esempi di domande

- Quanti pazienti sono ipertesi?
- Quanti pazienti sono stati visitati nel 2020?
- Qual è la pressione sistolica media nelle visite con diabete?
- Quanti pazienti diabetici ci sono per sesso?
- Quali concetti ricorrono nelle note che menzionano il dolore toracico?

## Struttura del progetto

```text
ChatBot/
├── .streamlit/
│   └── config.toml        # tema e server solo su 127.0.0.1
├── app.py                 # interfaccia Streamlit
├── assets/                # grafica: logo, illustrazione, onde e style.css
├── pyproject.toml         # configurazione di pytest
├── requirements.txt
├── requirements-lock.txt
├── README.md
├── RELAZIONE.md           # relazione tecnica
├── data/                  # dataset e database locali, non versionati
├── atlas/                 # codice del chatbot
│   ├── wincare.py         # assistente e formattazione risposte
│   ├── agent.py           # instradamento sql / rag / rifiuto
│   ├── llm.py             # client Ollama con output JSON
│   ├── dataset.py         # caricamento CSV e creazione SQLite
│   ├── sql/               # percorso SQL
│   │   ├── schema.py      # colonne della tabella visite
│   │   ├── text_to_sql.py # traduzione domanda → query SQL
│   │   └── query.py       # controllo della query, sola lettura
│   └── rag/               # percorso RAG sulle note
│       ├── config.py      # parametri del retrieval
│       ├── note.py        # vocabolario controllato delle note
│       ├── note_index.py  # indice BM25 + BGE-M3 con RRF
│       ├── note_search.py # aggregazione delle evidenze
│       └── note_chat.py   # risposta RAG vincolata
├── valutazione/           # non usata dall'app
│   ├── benchmark.py       # 72 domande SQL e 15 non risolvibili
│   ├── eval.py            # valutazione Text-to-SQL
│   ├── eval_rag.py        # valutazione del retrieval sulle note
│   ├── eval_split.py      # valutazione sul sottoinsieme di test
│   └── split.py           # separazione per paziente
└── tests/
    ├── test_note_rag.py
    ├── test_ollama.py
    └── test_sql.py
```

## Privacy

Il sistema implementa:

- accesso al database in sola lettura;
- controllo di ogni query prima dell'esecuzione
  (una sola SELECT, solo aggregati, colonne ammesse);
- restituzione di risultati aggregati;
- soglia minima di 10 pazienti distinti;
- vocabolario clinico controllato per le note;
- elaborazione locale tramite Ollama.

Le note originali e gli identificativi dei pazienti
non vengono trasmessi al modello generativo.

## Valutazione

Il benchmark SQL contiene 72 domande: 60 distribuite
su tre livelli di difficoltà, 12 sulle capacità estese
(soglie, percentuali, sesso, intervalli di anni, OR,
massimi) e 15 domande non risolvibili.

Gli script si trovano nella cartella valutazione e si
lanciano dalla cartella ChatBot come moduli (-m):

```powershell
.\.venv\Scripts\python.exe -m valutazione.benchmark
.\.venv\Scripts\python.exe -m valutazione.eval
```

Valutazione RAG:

```powershell
.\.venv\Scripts\python.exe -m valutazione.eval_rag
```

Separazione e valutazione per paziente:

```powershell
.\.venv\Scripts\python.exe -m valutazione.split
.\.venv\Scripts\python.exe -m valutazione.eval_split
.\.venv\Scripts\python.exe -m valutazione.eval_rag --split
```

Gli script salvano i risultati in data/risultati_benchmark.json
e data/risultati_split.json.

Test automatici (dati sintetici, non richiedono
il dataset né Ollama):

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
di operazioni, filtri e raggruppamenti (vedi
"Domande supportate").

Lo stesso messaggio di rifiuto viene usato sia quando
il dataset non contiene l'informazione richiesta sia
quando l'informazione è presente ma l'operazione non
è supportata dal sistema.

La rappresentazione delle note mediante vocabolario
controllato comporta una perdita di contesto semantico:
le negazioni non vengono distinte, per cui
"nega dolore toracico" conta come menzione
di dolore toracico. Le risposte RAG descrivono
menzioni testuali e non diagnosi cliniche confermate.

Le co-occorrenze RAG sono calcolate sui 50 pazienti
recuperati, non su tutte le note che contengono
il concetto.

La soglia minima vale per ogni singola risposta: non
impedisce di ricavare gruppi più piccoli confrontando
più interrogazioni tra loro.

La valutazione dopo l'ottimizzazione utilizza lo stesso
benchmark della valutazione iniziale. La separazione
per paziente è stata introdotta dopo lo sviluppo e
non costituisce pertanto un test completamente indipendente.
