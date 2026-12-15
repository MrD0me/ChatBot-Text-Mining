
# ATLAS — WINCARE

Assistente locale per l'interrogazione in linguaggio
naturale del dataset clinico WINCARE.

## Architettura

Il sistema utilizza Qwen3 4B Instruct per instradare
le domande verso tre percorsi:

- SQL: interrogazioni aggregate dei dati strutturati.
- RAG: domande sul contenuto delle note cliniche.
- Rifiuto: richieste non supportate o non autorizzate.

Nel percorso SQL, il modello scrive una query SQL.
Prima dell'esecuzione, Python la controlla con sqlglot
(solo risultati aggregati sulla tabella visite) e le
aggiunge la soglia di 10 pazienti; la query viene poi
eseguita su SQLite in sola lettura.

Nel percorso RAG, le note sono salvate in un database
vettoriale ChromaDB con embedding BGE-M3 e i dati codificati
della visita come metadati. Il modello prepara un piano
di ricerca (testo da cercare e filtri), la ricerca combina
ChromaDB e BM25 mediante Reciprocal Rank Fusion e Qwen3
legge le note recuperate, rispondendo con citazioni [1], [2]…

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

Il percorso RAG risponde a domande su ciò che i medici
scrivono nelle note: sintomi riferiti, esami richiesti,
decisioni e motivazioni terapeutiche. La domanda può
restringere il gruppo con le colonne codificate (diagnosi,
classi di farmaci, cambio di terapia), il sesso o un anno.

Il processo è il seguente:

1. Qwen3 trasforma la domanda in un piano di ricerca:
   cosa cercare nel testo e quali filtri applicare.
2. Se il gruppo filtrato ha meno di 10 pazienti distinti,
   la richiesta viene rifiutata senza recuperare note.
3. La ricerca ibrida (ChromaDB + BM25, fusi con RRF)
   restituisce le 8 note più pertinenti, al massimo una
   per paziente. Le sigle della domanda vengono espanse
   (per esempio "DM2" → "diabete mellito tipo 2").
4. Qwen3 riceve le note numerate, senza identificativi,
   e risponde citandole. Il codice verifica che ogni
   citazione corrisponda a una nota fornita.
5. Sotto la risposta compare il pannello "Fonti" con gli
   estratti delle note citate: sesso, età, mese della
   visita e testo con le date ridotte al mese.

### Messaggi di risposta

| Messaggio | Significato |
|---|---|
| Non sono disponibili informazioni sufficienti per rispondere. | Domanda rifiutata dall'agente, per cui il modello non trova una query SQL o con una condizione temporale non supportata dal percorso RAG. |
| Non posso rispondere: sono consentiti soltanto risultati aggregati sulle visite. | Query SQL respinta dal controllo. |
| Non posso fornire il risultato: riguarderebbe meno di 10 pazienti. | Risultato SQL nascosto dalla soglia di 10 pazienti distinti. |
| Non posso fornire un risultato per questa richiesta. | Gruppo filtrato del percorso RAG con meno di 10 pazienti distinti. |
| Non sono disponibili evidenze sufficienti. | Le note recuperate non permettono di rispondere alla domanda. |
| Impossibile elaborare la richiesta. | Errore tecnico (Ollama non raggiungibile, risposta del modello non valida o senza citazioni corrette, database mancante). |
| L'indice delle note cliniche non è ancora stato costruito. | Manca il database vettoriale: vedere "Preparazione del dataset". |

## Requisiti

- Python 3.13
- Ollama
- Dataset WINCARE fornito per il progetto
- Modello Qwen3 4B Instruct
- Modello BAAI/bge-m3
- ChromaDB (database vettoriale locale)

Gli esperimenti sono stati eseguiti su Windows 11.
La costruzione del database vettoriale usa la GPU
NVIDIA se disponibile (nei nostri esperimenti una
RTX 4060 Laptop), altrimenti la CPU; le ricerche
dell'app calcolano l'embedding della domanda su CPU.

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

Facoltativo, con GPU NVIDIA: pip installa di default
PyTorch per sola CPU. Per costruire l'indice sulla GPU
(pochi minuti invece di circa un'ora) installare la
versione con CUDA:

```powershell
.\.venv\Scripts\python.exe -m pip install "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
```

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
BGE-M3 soltanto dalla cache locale e ChromaDB viene
aperto con la telemetria disattivata.

## Preparazione del dataset

Creare la cartella data dentro ChatBot e inserirvi il file:

```text
data/wincare_visite_anonym.csv
```

Generare il database SQLite:

```powershell
.\.venv\Scripts\python.exe -c "from atlas.dataset import crea_database; print(crea_database())"
```

Costruire il database vettoriale delle note (una volta sola;
con la sola CPU può richiedere diversi minuti):

```powershell
.\.venv\Scripts\python.exe -m atlas.rag.indice
```

L'indice viene salvato in data/indice_note e va ricostruito
solo se cambia il dataset.

Il dataset, il database e l'indice devono rimanere locali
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
apre il database vettoriale dal disco e carica BGE-M3;
le richieste successive della stessa sessione li
riutilizzano.

## Esempi di domande

- Quanti pazienti sono ipertesi?
- Quanti pazienti sono stati visitati nel 2020?
- Qual è la pressione sistolica media nelle visite con diabete?
- Quanti pazienti diabetici ci sono per sesso?
- Come viene descritta la dispnea nelle note dei pazienti diabetici?
- Quali esami vengono richiesti ai pazienti con dolore toracico?
- Cosa scrivono i medici quando cambiano la terapia?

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
│       ├── config.py      # parametri del retrieval e percorso dell'indice
│       ├── documenti.py   # visite → documenti: nota mascherata + metadati
│       ├── indice.py      # database vettoriale ChromaDB, BM25 e RRF
│       ├── sigle.py       # espansione delle sigle nella domanda
│       └── risposta.py    # piano di ricerca, risposta con citazioni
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
- risultati SQL soltanto aggregati;
- soglia minima di 10 pazienti distinti, anche sul
  gruppo filtrato del percorso RAG;
- note con date ridotte al mese ed email e codici
  numerici lunghi rimossi;
- elaborazione locale tramite Ollama e ChromaDB.

Gli identificativi dei pazienti e delle visite non
vengono trasmessi al modello generativo né mostrati
nelle fonti.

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

Gli script salvano i risultati in data/risultati_benchmark.json,
data/risultati_split.json e data/risultati_rag.json.

La valutazione RAG confronta ricerca semantica, lessicale e
ibrida (0,8/0,2 e 0,5/0,5) su 15 ricerche di prova, con
Precision@8, Precision@20, Precision normalizzata e MRR; una
nota è pertinente se contiene il termine cercato. Le ricerche
senza note pertinenti sono escluse dalle medie. Un secondo
gruppo di 6 parafrasi ("mal di testa", "gonfiore alle gambe")
misura il contributo della ricerca semantica; con --con-piano
le parafrasi vengono valutate anche dopo la riscrittura del
piano di ricerca di Qwen3 (richiede Ollama).

Risultati principali: Execution accuracy SQL 72/72
(60 domande e 12 estese), rifiuti 15/15; Precision@8 RAG
(ibrida 0,5/0,5) 96,88% sull'archivio completo e 94,79%
sul sottoinsieme di test.

Test automatici (dati sintetici, non richiedono
il dataset né Ollama):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Riproducibilità

Ambiente sperimentale:

- Python: 3.13.7
- SQLite: 3.50.4
- Ollama: 0.40.22
- PyTorch: 2.15.0 (CUDA 13.2 per l'indice)
- Modello: qwen3:4b-instruct
- ID modello Ollama: 0edcdef34593
- Embedding: BAAI/bge-m3
- Revisione BGE-M3: 5617a9f61b028005a4858fdac845db406aefb181
- Seed: 42
- Temperatura: 0
- Split per paziente: 80/20
- RRF k: 60
- Peso semantico: 0,5
- Peso lessicale: 0,5
- Candidati per retriever: 100
- Note passate al modello: 8, una per paziente
- Contesto Qwen3 per la risposta RAG: 8192 token
- ChromaDB: 1.5.9, distanza coseno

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

Le risposte RAG descrivono quanto scritto nelle 8 note
recuperate, non l'intero archivio: non sono stime di
frequenza né diagnosi cliniche confermate.

L'interpretazione di negazioni, sigle e riferimenti a
familiari è affidata al modello generativo e può essere
errata; le fonti mostrate permettono di verificarla.

Il mascheramento delle note è basato su regole e non
garantisce la rimozione di ogni dato identificativo
eventualmente presente nel testo libero.

La soglia minima vale per ogni singola risposta: non
impedisce di ricavare gruppi più piccoli confrontando
più interrogazioni tra loro.

La valutazione dopo l'ottimizzazione utilizza lo stesso
benchmark della valutazione iniziale. La separazione
per paziente è stata introdotta dopo lo sviluppo e
non costituisce pertanto un test completamente indipendente.
