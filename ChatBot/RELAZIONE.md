
# ATLAS — WINCARE

## Relazione tecnica

- Università degli Studi di Napoli Federico II — DIETI
- Corso di Text Mining
- Docente: Prof.ssa Flora Amato
- Anno accademico 2026/2027

**Traccia 3 — Chiedere ai dati in italiano**

## 1. Obiettivo del progetto

ATLAS è un assistente conversazionale progettato per
consentire la consultazione del dataset clinico WINCARE
attraverso domande formulate in lingua italiana.

L'obiettivo è permettere l'accesso ai dati strutturati
e alle informazioni testuali senza richiedere all'utente
conoscenze del linguaggio SQL.

Il sistema integra due modalità di interrogazione:
Text-to-SQL per i dati strutturati e Retrieval-Augmented
Generation (RAG) per le note cliniche.

Un agente basato su un modello linguistico locale
seleziona la modalità più appropriata oppure rifiuta
la domanda quando non risulta supportata.

Particolare attenzione è stata dedicata alla restituzione
di informazioni aggregate e alla protezione dei dati
individuali.

## 2. Analisi e preparazione del dataset

Il dataset utilizzato è contenuto nel file
wincare_visite_anonym.csv.

| Caratteristica | Valore |
|---|---:|
| Visite | 14.145 |
| Pazienti distinti | 4.104 |
| Colonne originali | 57 |
| Note cliniche | 14.145 |
| Lunghezza media delle note | 288,02 caratteri |
| Lunghezza massima delle note | 659 caratteri |

Ogni riga rappresenta una visita clinica.
Uno stesso paziente può essere associato a più visite.

Questa struttura richiede di distinguere il conteggio
delle visite dal conteggio dei pazienti distinti.

### 2.1 Dati strutturati

Il dataset viene caricato mediante Pandas e trasferito
in un database SQLite.

Durante la preparazione vengono escluse le colonne
relative alla residenza, alla provenienza, all'anno di
nascita, ai giorni trascorsi dalla prima visita e alle
note cliniche.

Le date delle visite vengono convertite nel formato
anno-mese, riducendone la precisione temporale.

I valori numerici mancanti vengono mantenuti come NULL,
senza introdurre procedure di imputazione.

La tabella risultante contiene 51 colonne e conserva
tutte le visite e tutti i pazienti del dataset originale.

### 2.2 Note cliniche

Le note vengono elaborate separatamente rispetto
ai dati strutturati.

L'analisi preliminare ha individuato 437 note contenenti
possibili date precise mediante espressioni regolari.

Per ridurre il rischio di utilizzare informazioni
identificative è stato introdotto un vocabolario
controllato composto da 23 concetti clinici.

Dalle note vengono estratti esclusivamente i termini
appartenenti a tale vocabolario.

| Caratteristica | Valore |
|---|---:|
| Note originali | 14.145 |
| Note indicizzabili | 13.921 |
| Note escluse | 224 |
| Copertura | 98,42% |
| Pazienti rappresentati | 4.063 |
| Testi distinti dopo la preparazione | 2.676 |

La rappresentazione ottenuta non conserva il testo
originale, ma soltanto le menzioni dei concetti
autorizzati.

Questa scelta riduce il rischio di divulgazione,
introducendo tuttavia una perdita di contesto
semantico, in particolare riguardo alle negazioni.

## 3. Architettura del sistema

Il sistema è organizzato in moduli Python indipendenti.

```mermaid
flowchart TD
    A[Domanda in italiano] --> B[Agente Qwen3]
    B --> C[Text-to-SQL]
    B --> D[RAG]
    B --> E[Rifiuto]
    C --> I[Controllo della query e soglia]
    I --> F[SQLite in sola lettura]
    D --> G[BM25 e BGE-M3]
    G --> H[Fusione RRF]
    H --> J[Aggregazione evidenze]
    F --> K[Risposta]
    J --> K
    E --> K
```

Il modello generativo utilizzato è Qwen3 4B Instruct,
eseguito mediante Ollama.

Le comunicazioni con il modello avvengono tramite
l'indirizzo locale 127.0.0.1 sulla porta 11434.

Non vengono utilizzati servizi LLM esterni
durante il funzionamento dell'applicazione.

## 4. Agente di instradamento

L'agente interpreta la domanda e produce una risposta
JSON contenente il percorso selezionato.

I percorsi disponibili sono:

- sql: interrogazione dei dati strutturati;
- rag: consultazione delle menzioni nelle note cliniche;
- rifiuto: domanda non supportata o non autorizzata.

Nel percorso RAG viene inoltre selezionato un concetto
appartenente al vocabolario clinico.

Lo schema JSON viene validato mediante Pydantic.

L'agente non calcola direttamente i risultati e non
dispone di accesso diretto al database.

## 5. Text-to-SQL

Il modello linguistico traduce la domanda direttamente
in una query SQL sulla tabella visite. Prima di essere
eseguita, la query viene controllata in Python: se non
rispetta le regole non viene eseguita, altrimenti le
viene aggiunta la soglia di 10 pazienti distinti.

```mermaid
flowchart LR
    A[Domanda] --> B[Qwen3: query SQL]
    B --> C[Controllo sqlglot]
    C -- regola violata --> R[Rifiuto]
    C --> D[SQLite in sola lettura]
    D --> E[Risposta formattata da Python]
```

### 5.1 Generazione della query

Il prompt contiene la descrizione delle colonne della
tabella (modulo schema.py), le regole di scrittura e
quattro esempi, diversi dalle domande del benchmark.
Le regole indicano, tra l'altro, che "quanti pazienti"
corrisponde a COUNT(DISTINCT id_paziente), "quante
visite" a COUNT(*) e che l'anno si ricava con
substr(data_visita, 1, 4).

Il modello restituisce un JSON validato con Pydantic,
con la query e una breve etichetta in italiano:

```json
{"sql": "SELECT COUNT(DISTINCT id_paziente) AS pazienti FROM visite WHERE ipertensione = 1",
 "descrizione": "Pazienti con ipertensione registrata"}
```

Se la domanda richiede informazioni assenti dalla
tabella, la query è null e ATLAS risponde con un rifiuto.

### 5.2 Controllo della query

La query viene letta con la libreria sqlglot, che la
trasforma in un albero sintattico: il controllo lavora
sulla struttura della query e non sul testo.

La query viene respinta se:

- non è una sola istruzione SELECT;
- usa tabelle diverse da visite, join, sottoquery,
  CTE o funzioni finestra;
- usa funzioni diverse da aggregati (COUNT, AVG, SUM,
  MIN, MAX) e poche funzioni di calcolo (SUBSTR, ROUND,
  CAST, ABS, COALESCE, NULLIF, CASE);
- usa colonne non presenti nello schema;
- usa id_paziente fuori da COUNT;
- restituisce colonne non aggregate che non sono
  nel GROUP BY.

Una query accettata viene modificata prima
dell'esecuzione:

- all'HAVING si aggiunge
  COUNT(DISTINCT id_paziente) >= 10;
- per ogni aggregato su una colonna si aggiunge la
  condizione che almeno 10 pazienti abbiano quel valore
  registrato;
- per ogni chiave del GROUP BY si aggiunge al WHERE
  la condizione che la chiave non sia NULL.

Ad esempio, la query del modello:

```sql
SELECT sesso, AVG(bmi) AS bmi_medio
FROM visite WHERE diabete = 1 GROUP BY sesso
```

viene eseguita come:

```sql
SELECT sesso, AVG(bmi) AS bmi_medio
FROM visite WHERE diabete = 1 AND NOT sesso IS NULL
GROUP BY sesso
HAVING COUNT(DISTINCT id_paziente) >= 10
   AND COUNT(DISTINCT CASE WHEN bmi IS NOT NULL
                      THEN id_paziente END) >= 10
```

### 5.3 Risposta

Il risultato calcolato da SQLite non viene inviato al
modello. Python compone la risposta con l'etichetta
del modello e i valori del database, arrotondati a
due decimali:

```text
Pazienti con ipertensione registrata: 2069.
```

Per i raggruppamenti viene mostrata una riga per
gruppo, con la precisazione che sono riportati soltanto
i gruppi con almeno 10 pazienti.

Il modello linguistico non genera il valore numerico
della risposta.

### 5.4 Prima versione: piano JSON

Nella prima versione il modello non scriveva SQL, ma
compilava un piano JSON con cinque campi a valori fissi:
operazione (conteggio pazienti, conteggio visite, media),
colonna numerica, filtri binari, un anno e un
raggruppamento per anno o sesso. Un compilatore Python
traduceva il piano in una query parametrizzata.

La sicurezza era garantita per costruzione, ma ogni
domanda fuori dai cinque campi veniva rifiutata: soglie
sui valori numerici, percentuali, filtri per sesso,
intervalli di anni, minimi e massimi. La versione
attuale supera questi limiti spostando la sicurezza
nel controllo della query; il confronto sperimentale
tra le due versioni è riportato nella sezione 8.6.

## 6. Retrieval-Augmented Generation

Il modulo RAG consente la ricerca di concetti clinici
nelle note preparate.

Ogni nota costituisce una singola unità documentale,
considerata la ridotta lunghezza media dei testi.

### 6.1 Ricerca lessicale

La ricerca lessicale utilizza BM25Okapi, implementato
attraverso la libreria rank-bm25.

I documenti e le interrogazioni vengono tokenizzati
mediante espressioni regolari.

BM25 assegna un punteggio di rilevanza considerando
la frequenza dei termini, la loro diffusione nel corpus
e la lunghezza dei documenti.

### 6.2 Ricerca semantica

La ricerca semantica utilizza il modello BAAI/bge-m3
attraverso Sentence Transformers.

Ogni testo viene rappresentato mediante un embedding
normalizzato di dimensione 1024.

La similarità tra domanda e documento viene calcolata
attraverso il prodotto scalare dei vettori normalizzati,
equivalente alla similarità coseno.

Per ridurre il costo computazionale, gli embedding
vengono calcolati una sola volta per ciascun testo
distinto e successivamente associati alle note
corrispondenti.

### 6.3 Fusione delle classifiche

Le classifiche prodotte da BM25 e dalla ricerca
semantica vengono combinate mediante una versione
pesata di Reciprocal Rank Fusion:

$$
RRF(d) =
\frac{0.8}{60+r_s(d)}
+
\frac{0.2}{60+r_l(d)}
$$

dove r_s e r_l indicano rispettivamente il rango
semantico e quello lessicale del documento.

Il contributo lessicale viene considerato soltanto
in presenza di termini condivisi con l'interrogazione.

Ai documenti con punteggi identici viene assegnato
lo stesso rango.

I pesi utilizzati sono:

| Parametro | Valore |
|---|---:|
| Peso semantico | 0,8 |
| Peso lessicale | 0,2 |
| Costante RRF | 60 |
| Top-k | 50 |

Dopo la fusione viene selezionata al massimo una nota
per paziente, fino a raggiungere 50 pazienti distinti.

### 6.4 Aggregazione e generazione

Dalle note recuperate vengono conservate esclusivamente
quelle contenenti il concetto cercato.

Un concetto associato viene incluso nelle evidenze
soltanto quando compare nelle note recuperate di
almeno 10 pazienti distinti.

Le co-occorrenze sono quindi calcolate sui pazienti
recuperati (al massimo 50), non su tutte le note
che contengono il concetto.

Qwen3 riceve esclusivamente le evidenze aggregate.

La generazione è vincolata mediante uno schema JSON
costruito dinamicamente a partire dalle formulazioni
consentite: il modello sceglie una tra due frasi
predefinite che contengono già il concetto e l'elenco
dei concetti associati, senza poter aggiungere testo.

Le risposte descrivono co-occorrenze testuali,
non diagnosi confermate o correlazioni cliniche.

## 7. Guardrail e privacy

### 7.1 Protezione SQL

Il database viene aperto in modalità di sola lettura
con l'opzione mode=ro e il parametro query_only.

Ogni query scritta dal modello viene controllata
prima dell'esecuzione (sezione 5.2):

- una sola SELECT sulla tabella visite;
- soltanto funzioni e colonne ammesse;
- soltanto risultati aggregati;
- id_paziente utilizzabile solo all'interno di COUNT;
- una soglia minima di 10 pazienti distinti, aggiunta
  dal codice a ogni query.

Per medie, minimi, massimi e somme, la soglia considera
esclusivamente i pazienti associati a valori non mancanti.

La protezione è implementata nel codice e non viene
affidata alle istruzioni del modello: anche una query
sfuggita al controllo non potrebbe modificare i dati,
perché il database è aperto in sola lettura.

La soglia si applica a ogni singola risposta.
Una versione precedente del sistema includeva anche
un controllo delle differenze tra risposte successive
(controllo delle coorti); poiché non è richiesto dalla
traccia ed è stato giudicato eccessivamente restrittivo,
è stato rimosso nella versione finale.

### 7.2 Protezione delle informazioni testuali

Il RAG utilizza esclusivamente termini appartenenti
al vocabolario clinico controllato.

Non vengono mostrate note individuali o identificativi
dei pazienti.

Le evidenze vengono aggregate prima di essere
trasmesse al modello generativo.

### 7.3 Esecuzione locale

L'interfaccia Streamlit è configurata per essere
accessibile soltanto attraverso l'indirizzo locale
127.0.0.1.

Il dataset, il database e gli indici locali sono
esclusi dal repository mediante .gitignore.

## 8. Valutazione Text-to-SQL

Il benchmark comprende 87 domande:

| Categoria | Numero |
|---|---:|
| Facile | 20 |
| Medio | 20 |
| Difficile | 20 |
| Estese | 12 |
| Non risolvibili | 15 |
| Totale | 87 |

Le domande facili riguardano prevalentemente
conteggi e medie.

Le domande di difficoltà media introducono filtri
clinici, temporali e raggruppamenti.

Le domande difficili combinano più condizioni,
aggregazioni e raggruppamenti.

Le 12 domande estese, aggiunte con il passaggio alla
query generata dal modello, riguardano operazioni che
la prima versione non supportava: soglie sui valori
numerici, filtri per sesso, intervalli di anni,
condizioni in OR, massimi e percentuali. Le loro query
di riferimento sono state scritte prima di osservare
le risposte del modello.

Per ciascuna delle 72 domande SQL è stata definita
una query di riferimento indipendente dal sistema.

Le 15 domande non risolvibili richiedono informazioni
assenti dal dataset, come reddito, gruppo sanguigno,
vitamina D, TSH o durata delle visite.

Una domanda non risolvibile è considerata gestita
correttamente quando l'agente la rifiuta oppure quando,
instradata verso SQL, il modello non produce alcuna
query o la query viene respinta dal controllo.

### 8.1 Metriche

La metrica principale è l'execution accuracy:

$$
EA = \frac{N_{corrette}}{N_{totali}}
$$

Una risposta viene considerata corretta quando
il risultato coincide con quello della query
di riferimento, utilizzando una tolleranza
numerica per i valori in virgola mobile.

Gli errori di instradamento e i risultati nascosti
dalla soglia minima vengono conteggiati come insuccessi
nella valutazione end-to-end delle domande SQL.

Sono inoltre misurati il tasso di instradamento
corretto, il tasso di rifiuto delle domande non
risolvibili e i tempi di elaborazione.

### 8.2 Valutazione iniziale

Le sezioni 8.2-8.5 riguardano la prima versione del
sistema, basata sul piano JSON (sezione 5.4), e le
60 domande dei tre livelli.

| Livello | Risposte corrette | Accuracy |
|---|---:|---:|
| Facile | 18/20 | 90,0% |
| Medio | 17/20 | 85,0% |
| Difficile | 11/20 | 55,0% |
| Totale | 46/60 | 76,7% |

L'analisi degli errori ha evidenziato:

- instradamento errato di cinque domande;
- omissione di alcuni filtri temporali;
- introduzione di filtri binari non richiesti;
- blocchi prudenziali dovuti ai controlli sulle coorti.

### 8.3 Ottimizzazione

A partire dagli errori osservati sono stati introdotti
quattro interventi:

1. Inserimento delle colonne disponibili nel prompt
   dell'agente di instradamento.
2. Miglioramento dell'estrazione degli anni.
3. Rappresentazione dei filtri mediante una lista
   di condizioni esplicite.
4. Normalizzazione della colonna numerica nelle
   operazioni di conteggio.

I guardrail di privacy sono rimasti invariati.

### 8.4 Valutazione successiva all'ottimizzazione

Dopo gli interventi descritti, con il controllo delle
coorti ancora attivo, l'execution accuracy era pari
a 55/60 (91,7%): due insuccessi riguardavano la
pressione diastolica e tre corrispondevano a risultati
tradotti correttamente ma bloccati dal controllo
delle coorti.

### 8.5 Versione con piano JSON senza controllo delle coorti

La versione con piano JSON, senza il controllo delle
coorti, è stata valutata nuovamente sulle 60 domande.

| Livello | Risposte corrette | Accuracy |
|---|---:|---:|
| Facile | 20/20 | 100,0% |
| Medio | 20/20 | 100,0% |
| Difficile | 19/20 | 95,0% |
| Totale | 59/60 | 98,3% |

| Metrica | Iniziale | Ottimizzata | Piano JSON |
|---|---:|---:|---:|
| Execution accuracy | 76,7% | 91,7% | 98,3% |
| Routing SQL | 91,7% | 100,0% | 98,3% |
| Rifiuti corretti | 15/15 | 15/15 | 15/15 |
| Tempo medio SQL | 5,51 s | 7,36 s | 2,40 s |
| Tempo medio rifiuto | 1,94 s | 1,88 s | 1,15 s |
| Errori tecnici | 0 | 0 | 0 |

Le tre interrogazioni prima bloccate ricevono ora
una risposta corretta. In questa esecuzione risultano
corrette anche le due domande sulla pressione
diastolica, mentre l'unico insuccesso riguarda una
domanda con raggruppamento per sesso e filtro
temporale, instradata erroneamente verso il rifiuto.
Nonostante temperatura 0 e seed fissato, le risposte
del modello possono quindi variare leggermente tra
esecuzioni diverse.

La riduzione dei tempi dipende in parte dall'assenza
delle interrogazioni aggiuntive richieste dal controllo
delle coorti e in parte dallo stato di caricamento
del modello e dalle risorse disponibili.

Le valutazioni successive alla prima sono state
effettuate sullo stesso benchmark utilizzato per
l'analisi degli errori e non costituiscono pertanto
una verifica indipendente.

### 8.6 Valutazione della versione finale

La versione finale, con la query scritta dal modello,
è stata valutata sull'intero benchmark, comprese le
12 domande estese.

| Livello | Risposte corrette | Accuracy |
|---|---:|---:|
| Facile | 20/20 | 100,0% |
| Medio | 20/20 | 100,0% |
| Difficile | 20/20 | 100,0% |
| Estese | 12/12 | 100,0% |
| Totale | 72/72 | 100,0% |

| Metrica | Piano JSON | Query del modello |
|---|---:|---:|
| Execution accuracy (60 domande) | 59/60 (98,3%) | 60/60 (100,0%) |
| Execution accuracy (12 estese) | non supportate | 12/12 (100,0%) |
| Routing SQL | 98,3% | 100,0% |
| Rifiuti corretti | 15/15 | 15/15 |
| Tempo medio SQL | 2,40 s | 1,58 s |
| Tempo medio rifiuto | 1,15 s | 0,34 s |
| Errori tecnici | 0 | 0 |

Il primo giro di valutazione della nuova versione aveva
dato 54/60: tutti e sei gli errori erano dovuti
all'agente, che rifiutava domande valide perché il suo
prompt chiedeva di rifiutare le "operazioni non
supportate". Le domande arrivate al percorso SQL erano
già tutte corrette. Corretta quella riga del prompt,
l'instradamento è risultato corretto per tutte le
72 domande.

Anche questa correzione è stata fatta dopo aver
osservato gli errori sullo stesso benchmark. Le 12
domande estese sono state scritte dopo la correzione,
con le query di riferimento definite prima di
osservare le risposte del modello.

## 9. Valutazione RAG

La valutazione del retrieval considera tutti
i 23 concetti del vocabolario clinico.

Un risultato è considerato pertinente quando
contiene una menzione esatta del concetto cercato.

La Precision@50 è calcolata come:

$$
P@50 = \frac{N_{pertinenti}}{50}
$$

È inoltre misurato un recupero normalizzato rispetto
al massimo numero di pazienti pertinenti recuperabili
entro il limite dei 50 risultati.

| Metrica | Risultato |
|---|---:|
| Concetti valutati | 23 |
| Precision@50 media | 88,87% |
| Recupero normalizzato | 92,00% |
| Aggregazioni corrette | 23/23 |
| Concetti non supportati rifiutati | 3/3 |
| Tempo indicizzazione | 82,93 s |
| Tempo medio retrieval | 52,2 ms |

La correttezza delle aggregazioni è verificata
confrontando le evidenze prodotte dal sistema
con quelle ricalcolate dallo script di valutazione
sugli stessi documenti recuperati. Il confronto
verifica quindi il codice di aggregazione, non
la qualità del recupero.

Poiché i testi indicizzati contengono soltanto
i termini del vocabolario, la Precision@50 indica
quanto spesso il ranking porta in cima le note che
contengono il concetto cercato.

La valutazione misura la corrispondenza delle
menzioni testuali e non la rilevanza clinica
o la qualità semantica complessiva delle risposte.

## 10. Separazione per paziente

È stata effettuata una separazione riproducibile
del dataset utilizzando il seed 42 e una proporzione
80/20 a livello di paziente.

| Caratteristica | Sviluppo | Test |
|---|---:|---:|
| Pazienti | 3.283 | 821 |
| Visite | 11.314 | 2.831 |

Nessun paziente compare in entrambi i sottoinsiemi.

I modelli utilizzati sono preaddestrati e non sono
state effettuate procedure di fine-tuning.

La separazione è stata introdotta dopo lo sviluppo
per effettuare una valutazione supplementare.

Poiché il dataset completo era già stato utilizzato
durante la progettazione, il sottoinsieme di test
non può essere considerato completamente indipendente.

### 10.1 Text-to-SQL sul sottoinsieme di test

Sul sottoinsieme di test, 68 delle 72 query
di riferimento restituiscono risultati dopo
l'applicazione della soglia minima.

Le altre quattro vengono valutate separatamente
in termini di mancata divulgazione.

| Livello | Risposte corrette | Accuracy |
|---|---:|---:|
| Facile | 20/20 | 100,0% |
| Medio | 19/19 | 100,0% |
| Difficile | 17/17 | 100,0% |
| Estese | 12/12 | 100,0% |
| Totale | 68/68 | 100,0% |

Tutti e quattro i casi privi di risultati divulgabili
non hanno prodotto informazioni.

Il tempo medio di elaborazione delle 68 domande
valutabili è pari a 1,49 secondi. Sulle stesse 56
domande dei tre livelli, la versione con piano JSON
otteneva 54/56 (96,4%) e, con il controllo delle
coorti attivo, 50/56 (89,3%).

### 10.2 RAG sul sottoinsieme di test

L'indice RAG viene ricostruito utilizzando
esclusivamente le note dei pazienti di test.

| Metrica | Dataset completo | Test |
|---|---:|---:|
| Note indicizzate | 13.921 | 2.794 |
| Pazienti indicizzati | 4.063 | 813 |
| Testi distinti | 2.676 | 953 |
| Precision@50 | 88,87% | 86,09% |
| Recupero normalizzato | 92,00% | 98,33% |
| Aggregazioni corrette | 23/23 | 23/23 |
| Rifiuti corretti | 3/3 | 3/3 |
| Tempo indicizzazione | 82,93 s | 25,00 s |
| Tempo medio retrieval | 52,2 ms | 47,5 ms |

Il sistema mantiene prestazioni comparabili
anche sul sottoinsieme di test.

## 11. Interfaccia e test automatici

L'applicazione presenta un'interfaccia conversazionale
realizzata mediante Streamlit.

Per ogni risposta vengono mostrati il risultato,
la modalità di interrogazione e il tempo di elaborazione.

L'indice RAG viene inizializzato alla prima richiesta
che ne necessita e mantenuto in memoria per le
interazioni successive della stessa sessione
del browser.

Per ogni risposta SQL è possibile mostrare anche la
query eseguita, attivando l'interruttore "Mostra la
query SQL sotto le risposte" nella finestra "?";
l'interruttore è spento di default.

La versione finale contiene 38 test automatici
realizzati mediante pytest.

| Componente | Test superati |
|---|---:|
| Comunicazione e validazione Ollama | 6/6 |
| Preparazione e aggregazione RAG | 7/7 |
| Controllo ed esecuzione delle query SQL | 25/25 |
| Totale | 38/38 |

I test utilizzano dati sintetici e componenti simulati,
senza richiedere l'accesso a dati clinici reali
né un'istanza attiva di Ollama.

## 12. Riproducibilità

Gli esperimenti sono stati effettuati su Windows 11,
utilizzando un ambiente Python virtuale.

| Componente | Versione |
|---|---|
| Python | 3.13.7 |
| SQLite | 3.50.4 |
| Ollama | 0.40.19 |
| PyTorch | 2.15.0 |
| Sentence Transformers | 5.1.2 |
| Transformers | 4.57.1 |
| Hugging Face Hub | 0.36.2 |
| Pandas | 3.1.2 |
| NumPy | 2.5.5 |
| rank-bm25 | 0.2.2 |
| Pydantic | 2.14.4 |
| sqlglot | 30.40.0 |
| Streamlit | 1.67.0 |
| Pytest | 9.2.0 |

Modello generativo:

- qwen3:4b-instruct
- ID Ollama: 0edcdef34593
- Temperatura: 0
- Seed: 42
- Finestra di contesto: 4096 token

Modello di embedding:

- BAAI/bge-m3
- Revisione: 5617a9f61b028005a4858fdac845db406aefb181
- Dimensione embedding: 1024
- Batch size: 16
- Dispositivo: CPU

Il repository contiene requirements.txt e
requirements-lock.txt per documentare le dipendenze.

Gli script di valutazione permettono di ripetere
gli esperimenti utilizzando il dataset originale.

I tempi riportati dipendono dall'ambiente hardware,
dallo stato di caricamento dei modelli e dalle
risorse disponibili durante l'esecuzione.

## 13. Limiti e sviluppi futuri

Il sistema presenta alcuni limiti.

Il Text-to-SQL opera su una sola tabella e soltanto
con risultati aggregati: sottoquery, join e
interrogazioni longitudinali (per esempio l'andamento
di un valore nelle visite successive dello stesso
paziente) non sono ammessi.

La sicurezza del percorso SQL dipende dalla completezza
delle regole del controllo, non più dalla struttura
chiusa del piano. Il modello può inoltre scrivere una
query valida ma con un significato diverso da quello
della domanda, per esempio contare le visite invece
dei pazienti.

La rappresentazione delle note mediante vocabolario
controllato non conserva negazioni e relazioni
semantiche complete: una nota con "nega dolore
toracico" viene conteggiata come menzione di
dolore toracico.

Le risposte RAG sono limitate alle co-occorrenze
dei concetti nelle note recuperate e non descrivono
necessariamente l'intero dataset. Le note che
contengono soltanto il concetto cercato ottengono
il punteggio più alto sia in BM25 sia nella ricerca
semantica: per i concetti più frequenti i 50 pazienti
recuperati possono non presentare altri concetti.

La soglia minima di 10 pazienti si applica a ogni
singola risposta e non impedisce di ricavare gruppi
più piccoli confrontando più interrogazioni tra loro
o informazioni provenienti dalle due pipeline.

## 14. Conclusioni

ATLAS realizza un sistema di consultazione in lingua
italiana del dataset WINCARE mediante l'integrazione
di un agente locale, Text-to-SQL e ricerca ibrida RAG.

L'architettura separa l'interpretazione linguistica
dall'esecuzione delle interrogazioni: il modello scrive
la query, ma il codice la controlla, le aggiunge la
soglia di privacy e calcola i risultati su un database
in sola lettura.

La valutazione finale sul dataset completo raggiunge
un'execution accuracy del 100% sulle 72 domande SQL,
comprese 12 domande su operazioni che la prima versione
basata su un piano JSON non supportava, con il
riconoscimento corretto delle 15 domande non risolvibili.
Il benchmark resta però limitato alle domande che
contiene e la correzione dell'agente è stata fatta
osservando gli errori sullo stesso benchmark.

La valutazione RAG raggiunge una Precision@50 media
dell'88,87% e la verifica delle aggregazioni risulta
corretta per tutti i 23 concetti considerati.

I risultati mostrano la fattibilità di un assistente
locale basato su un modello linguistico di dimensioni
contenute, utilizzando un'architettura modulare
e risorse computazionali accessibili.