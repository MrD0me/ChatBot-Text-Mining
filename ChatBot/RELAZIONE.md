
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

Ogni visita con una nota non vuota diventa un documento
del database vettoriale (14.145 note). Non è necessaria
una suddivisione in frammenti (chunking), considerata la
ridotta lunghezza dei testi: in media 288 caratteri.

Il documento è composto da:

- testo: la nota clinica mascherata;
- metadati: le colonne codificate della stessa visita
  (sesso, età, anno e mese, pressione, esami, diagnosi,
  classi di farmaci, cambio di terapia), utilizzate
  per filtrare la ricerca e come contesto per il modello;
- identificativi di paziente e visita, usati solo
  internamente.

L'analisi preliminare ha individuato 437 note contenenti
possibili date precise mediante espressioni regolari.
Il mascheramento riduce quindi le date al mese, la stessa
precisione del resto del dataset, e rimuove indirizzi
email e codici numerici di almeno sette cifre. Le colonne
su residenza, provenienza, anno di nascita e giorni
trascorsi dalla prima visita non vengono indicizzate.

Le note non vengono interpretate con regole né ridotte
a un vocabolario: negazioni, sigle e riferimenti a
familiari vengono interpretati dal modello generativo
al momento della risposta, leggendo il testo recuperato.

## 3. Architettura del sistema

Il sistema è organizzato in moduli Python indipendenti.

```mermaid
flowchart TD
    A[Domanda in italiano] --> B[Agente Qwen3]
    B --> C[Text-to-SQL]
    B --> D[Piano di ricerca]
    B --> E[Rifiuto]
    C --> I[Controllo della query e soglia]
    I --> F[SQLite in sola lettura]
    D --> L[Soglia sul gruppo filtrato]
    L --> G[ChromaDB + BM25]
    G --> H[Fusione RRF]
    H --> J[Qwen3 con note numerate]
    J --> M[Verifica citazioni]
    F --> K[Risposta]
    M --> K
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
- rag: domande sul contenuto testuale delle note
  cliniche (sintomi riferiti, esami richiesti,
  decisioni e motivazioni terapeutiche);
- rifiuto: domanda non supportata, non autorizzata
  o riferita a un singolo paziente.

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

Il modulo RAG risponde a domande sul contenuto delle
note cliniche. A differenza della versione precedente,
basata su un vocabolario controllato di 23 concetti e
su risposte predefinite, il modello generativo legge
le note recuperate e formula la risposta citandole.

Il processo si articola in quattro fasi:

1. pianificazione della ricerca;
2. recupero ibrido dal database vettoriale;
3. generazione della risposta con citazioni;
4. verifica delle citazioni e presentazione delle fonti.

### 6.1 Database vettoriale

Le note sono memorizzate in ChromaDB, un database
vettoriale locale salvato su disco. L'indice viene
costruito una sola volta mediante lo script
atlas.rag.indice e riaperto all'avvio dell'assistente,
senza ricalcolare gli embedding.

Ogni nota è rappresentata con il modello BAAI/bge-m3
(Sentence Transformers) mediante un embedding
normalizzato di dimensione 1024; la collezione usa la
distanza coseno con un indice HNSW. Le note identiche,
per esempio copiate tra visite, vengono codificate una
sola volta.

Insieme a ogni vettore vengono salvati il testo
mascherato e i metadati codificati della visita, che
permettono di restringere la ricerca con filtri
(per esempio diabete = 1, sesso = F, anno = 2019).

### 6.2 Pianificazione della ricerca

Qwen3 trasforma la domanda in un piano JSON validato
con Pydantic, che contiene:

- il testo da cercare nelle note;
- i filtri sulle colonne codificate;
- l'eventuale sesso.

L'anno viene estratto in modo deterministico con
un'espressione regolare: è ammesso un solo anno esplicito
("nel 2015"), mentre intervalli e confronti tra anni
portano a un rifiuto. Il percorso SQL, invece, gestisce
gli anni direttamente nella query.

Durante lo sviluppo il modello ha talvolta proposto
filtri non richiesti, anche in conflitto tra loro.
Il codice accetta quindi un filtro solo se la domanda
nomina la condizione corrispondente (per esempio
"diabet" per la colonna diabete, "insulin" per
tp_insul); un valore 0 richiede inoltre una negazione
("senza", "non"). I filtri non fondati o contraddittori
vengono scartati.

### 6.3 Recupero ibrido

Prima del recupero viene verificata la soglia di
privacy: se il gruppo di visite che rispetta i filtri
comprende meno di 10 pazienti distinti, la richiesta
viene rifiutata senza recuperare alcuna nota.

La ricerca combina due classifiche calcolate sulle
sole visite filtrate:

- semantica: interrogazione di ChromaDB con
  l'embedding della domanda e i filtri sui metadati
  (100 candidati);
- lessicale: BM25Okapi (rank-bm25) sui testi delle
  note, ricostruito in memoria all'apertura dell'indice;
  contribuiscono solo le note con almeno un termine
  in comune con la domanda.

Le sigle presenti nella domanda vengono espanse
(per esempio "DM2" → "diabete mellito tipo 2") e,
viceversa, alle forme estese viene aggiunta la sigla,
in modo da recuperare sia le note scritte con la sigla
sia quelle scritte per esteso. Le note non vengono
modificate.

Le due classifiche sono combinate mediante una versione
pesata di Reciprocal Rank Fusion:

$$
RRF(d) =
\frac{0.5}{60+r_s(d)}
+
\frac{0.5}{60+r_l(d)}
$$

dove r_s e r_l indicano rispettivamente il rango
semantico e quello lessicale del documento. Ai
documenti con punteggi identici viene assegnato
lo stesso rango.

Dopo la fusione vengono selezionate le 8 note migliori,
al massimo una per paziente e senza testi ripetuti.

I pesi 0,5/0,5 sostituiscono i valori 0,8/0,2 della
versione precedente, sulla base del confronto descritto
nella sezione 9.

| Parametro | Valore |
|---|---:|
| Peso semantico | 0,5 |
| Peso lessicale | 0,5 |
| Costante RRF | 60 |
| Candidati per retriever | 100 |
| Note passate al modello | 8 |

### 6.4 Generazione e verifica delle citazioni

Qwen3 riceve la domanda e le note recuperate, numerate
da [1] a [8]. Per ogni nota sono indicati sesso, età,
mese della visita e un riepilogo dei dati codificati;
gli identificativi di paziente e visita non vengono
trasmessi.

Le istruzioni richiedono di rispondere soltanto sulla
base delle note, di citare ogni affermazione, di
rispettare negazioni, storia pregressa e riferimenti
a familiari e di non formulare diagnosi o
raccomandazioni. La finestra di contesto per questa
chiamata è di 8192 token.

La risposta è un JSON con il testo e un indicatore
di sufficienza delle evidenze. Il codice verifica che
il testo contenga almeno una citazione e che ogni
citazione corrisponda a una nota fornita; in caso
contrario la generazione viene ripetuta una volta con
un richiamo esplicito e, se il problema persiste, la
risposta viene scartata.

Sotto la risposta l'interfaccia mostra il pannello
"Fonti" con gli estratti delle sole note citate:
sesso, età, mese della visita e testo mascherato.
Le fonti permettono di verificare ogni affermazione
del modello.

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

Nel percorso RAG la protezione si basa su:

- soglia minima di 10 pazienti distinti sul gruppo
  filtrato, verificata prima del recupero;
- al massimo una nota per paziente in ogni risposta;
- date ridotte al mese ed email e codici numerici
  lunghi rimossi dalle note;
- nessun identificativo di paziente o visita
  trasmesso al modello o mostrato nelle fonti;
- rifiuto delle richieste riferite a un singolo
  paziente da parte dell'agente.

A differenza dei risultati SQL, le risposte RAG
mostrano estratti delle singole note come fonti.
Il mascheramento è basato su regole e non garantisce
la rimozione di ogni dato identificativo eventualmente
presente nel testo libero; il dataset fornito è
comunque già anonimizzato e l'elaborazione avviene
interamente in locale.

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

Dopo l'introduzione del database vettoriale, ancora con
il piano JSON, le istruzioni dell'agente sono state
modificate (nuova descrizione del percorso RAG, rifiuto
esplicito delle richieste su un singolo paziente) ed è
cambiato l'ambiente di esecuzione (sezione 12). Il
benchmark è stato quindi ripetuto per verificare
l'assenza di regressioni.

| Metrica | Iniziale | Ottimizzata | Piano JSON | Piano JSON e RAG vettoriale |
|---|---:|---:|---:|---:|
| Execution accuracy | 76,7% | 91,7% | 98,3% | 100,0% |
| Routing SQL | 91,7% | 100,0% | 98,3% | 100,0% |
| Rifiuti corretti | 15/15 | 15/15 | 15/15 | 15/15 |
| Tempo medio SQL | 5,51 s | 7,36 s | 2,40 s | 1,64 s |
| Tempo medio rifiuto | 1,94 s | 1,88 s | 1,15 s | 0,27 s |
| Errori tecnici | 0 | 0 | 0 | 0 |

Nella versione con piano JSON le tre interrogazioni
prima bloccate ricevevano una risposta corretta e l'unico
insuccesso riguardava una domanda con raggruppamento
per sesso e filtro temporale, instradata erroneamente
verso il rifiuto. Nell'ultima esecuzione anche questa
domanda è stata instradata correttamente. Nonostante
temperatura 0 e seed fissato, le risposte del modello
possono variare leggermente tra esecuzioni e ambienti
diversi.

La riduzione dei tempi dipende in parte dall'assenza
delle interrogazioni aggiuntive richieste dal controllo
delle coorti e in parte dallo stato di caricamento
del modello e dalle risorse disponibili.

Le valutazioni successive alla prima sono state
effettuate sullo stesso benchmark utilizzato per
l'analisi degli errori e non costituiscono pertanto
una verifica indipendente.

### 8.6 Valutazione della versione finale

La versione finale, con la query scritta dal modello
e il percorso RAG con database vettoriale, è stata
valutata sull'intero benchmark, comprese le 12 domande
estese.

| Livello | Risposte corrette | Accuracy |
|---|---:|---:|
| Facile | 20/20 | 100,0% |
| Medio | 20/20 | 100,0% |
| Difficile | 20/20 | 100,0% |
| Estese | 12/12 | 100,0% |
| Totale | 72/72 | 100,0% |

| Metrica | Piano JSON e RAG vettoriale | Query del modello |
|---|---:|---:|
| Execution accuracy (60 domande) | 60/60 (100,0%) | 60/60 (100,0%) |
| Execution accuracy (12 estese) | non supportate | 12/12 (100,0%) |
| Routing SQL | 100,0% | 100,0% |
| Rifiuti corretti | 15/15 | 15/15 |
| Tempo medio SQL | 1,64 s | 1,43 s |
| Tempo medio rifiuto | 0,27 s | 0,28 s |
| Errori tecnici | 0 | 0 |

Le due versioni sono state valutate nello stesso
ambiente (sezione 12). Sulle 60 domande dei tre livelli
entrambe rispondono correttamente; la query del modello
risponde anche alle 12 domande estese, che il piano JSON
rifiutava, con un tempo medio leggermente inferiore.

Durante lo sviluppo, il primo giro di valutazione della
versione con query del modello aveva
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

### 9.1 Metodo

La valutazione del retrieval usa 15 ricerche di prova
su sintomi, esami e stili di vita (per esempio dispnea,
dolore toracico, edemi declivi, holter pressorio, dieta
iposodica). Una nota recuperata è considerata pertinente
se il suo testo contiene il termine cercato o una sua
variante (per esempio "angor" per il dolore toracico).

Tre ricerche (tosse da ACE-inibitore, vertigini,
astenia) non hanno alcuna nota pertinente nell'archivio
e sono escluse dalle medie: non misurano la qualità
dell'ordinamento. Restano 12 ricerche valutate.

Le metriche sono:

- Precision@k: note pertinenti tra le prime k, con
  k = 8 (note passate al modello) e k = 20;
- Precision normalizzata@k: note pertinenti divise per
  il massimo recuperabile, min(k, pazienti con note
  pertinenti), dato che la ricerca restituisce al
  massimo una nota per paziente;
- MRR: inverso della posizione della prima nota
  pertinente, mediato sulle ricerche.

$$
P@k = \frac{N_{pertinenti}(k)}{k}
\qquad
MRR = \frac{1}{|Q|}\sum_{q \in Q}\frac{1}{rank_q}
$$

Il criterio di pertinenza è lessicale e quindi favorisce
BM25 per costruzione: una nota pertinente scritta con
parole diverse conta come errore. Per stimare il
contributo della ricerca semantica è stato aggiunto un
secondo gruppo di 6 ricerche in parafrasi, formulate
con parole che non compaiono nel criterio di pertinenza
(per esempio "fiato corto quando cammina" per la
dispnea, "mal di testa" per la cefalea).

Sono confrontate quattro configurazioni: solo semantica
(ChromaDB), solo lessicale (BM25), ibrida 0,8/0,2
(versione precedente) e ibrida 0,5/0,5.

### 9.2 Risultati sull'archivio completo

| Configurazione | P@8 | P@20 | Pn@20 | MRR |
|---|---:|---:|---:|---:|
| Solo semantica | 90,63% | 86,25% | 86,56% | 1,000 |
| Solo lessicale | 100,00% | 98,33% | 100,00% | 1,000 |
| Ibrida 0,8/0,2 | 93,75% | 88,75% | 89,06% | 1,000 |
| Ibrida 0,5/0,5 | 96,88% | 95,83% | 96,98% | 1,000 |

| Parafrasi (6 ricerche) | Pn@8 | MRR | Pn@8 con piano | MRR con piano |
|---|---:|---:|---:|---:|
| Solo semantica | 25,00% | 0,366 | 27,08% | 0,565 |
| Solo lessicale | 18,75% | 0,333 | 18,75% | 0,343 |
| Ibrida 0,8/0,2 | 22,92% | 0,366 | 25,00% | 0,556 |
| Ibrida 0,5/0,5 | 22,92% | 0,398 | 29,17% | 0,630 |

La colonna "con piano" misura il retrieval dopo che
Qwen3 ha riscritto la domanda nel piano di ricerca,
come avviene nell'applicazione.

Tempi medi: costruzione dell'indice di 14.145 note su
GPU 167,7 s (circa 45 minuti stimati su CPU), apertura
dell'indice 8,6 s, ricerca 65 ms.

### 9.3 Discussione

Sulle ricerche con termini clinici la configurazione
ibrida 0,5/0,5 supera la 0,8/0,2 (P@8 96,88% contro
93,75%) e si avvicina alla sola ricerca lessicale,
che però è favorita dal criterio di valutazione.
Sulle parafrasi la ricerca lessicale è la più debole
e la ricerca semantica la più utile: la configurazione
0,5/0,5 combina i due comportamenti ed è stata adottata
nell'applicazione.

L'unica ricerca clinica con risultati inferiori è
"scompenso cardiaco" (62% con la configurazione 0,5/0,5,
38% con la 0,8/0,2): la ricerca semantica avvicina il
termine a espressioni frequenti nelle note come "buon
compenso", che BM25 invece distingue. Il contributo
lessicale corregge in parte questo errore.

Le parafrasi in linguaggio comune restano difficili per
tutte le configurazioni (Pn@8 inferiore al 30%). La
riscrittura del piano di ricerca migliora l'MRR, ma il
modello da 4 miliardi di parametri traduce solo una
parte delle espressioni nel lessico clinico (per esempio
"dolore al petto" → "dolore toracico"). Il gruppo di
parafrasi è piccolo e i valori sono quindi indicativi.

La valutazione riguarda il recupero e non la qualità
delle risposte generate. Su sei domande di prova
eseguite con l'assistente completo sul dataset reale,
le cinque domande sulle note hanno ricevuto risposte
con citazioni valide (da 1 a 8 fonti, 17-21 s) e la
richiesta riferita a un singolo paziente è stata
rifiutata.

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

| Livello | Piano JSON | Piano JSON e RAG vettoriale | Query del modello |
|---|---:|---:|---:|
| Facile | 19/20 (95,0%) | 20/20 (100,0%) | 20/20 (100,0%) |
| Medio | 19/19 (100,0%) | 19/19 (100,0%) | 19/19 (100,0%) |
| Difficile | 16/17 (94,1%) | 17/17 (100,0%) | 17/17 (100,0%) |
| Estese | non supportate | non supportate | 12/12 (100,0%) |
| Totale | 54/56 (96,4%) | 56/56 (100,0%) | 68/68 (100,0%) |
| Mancata divulgazione corretta | 4/4 | 4/4 | 4/4 |
| Tempo medio | 2,52 s | 1,48 s | 1,32 s |

Con il controllo delle coorti attivo, la versione con
piano JSON otteneva sullo stesso sottoinsieme 50/56
(89,3%).

### 10.2 RAG sul sottoinsieme di test

Per il sottoinsieme di test viene costruito un indice
ChromaDB temporaneo con le sole note dei pazienti di
test (29,7 s su GPU). Le ricerche valutate sono le
stesse 12 della sezione 9.

| Configurazione | P@8 completo | P@8 test | Pn@20 test | MRR test |
|---|---:|---:|---:|---:|
| Solo semantica | 90,63% | 83,33% | 79,58% | 0,917 |
| Solo lessicale | 100,00% | 95,83% | 99,58% | 1,000 |
| Ibrida 0,8/0,2 | 93,75% | 89,58% | 85,00% | 0,924 |
| Ibrida 0,5/0,5 | 96,88% | 94,79% | 99,58% | 1,000 |

Sul sottoinsieme di test la configurazione 0,5/0,5
resta migliore della 0,8/0,2. Sulle parafrasi i valori
sono simili a quelli dell'archivio completo (Pn@8 tra
21% e 35% a seconda della configurazione). La scelta
dei pesi è stata fatta osservando l'archivio completo,
che include anche i pazienti di test: come per il
Text-to-SQL, il sottoinsieme non costituisce una
verifica completamente indipendente.

## 11. Interfaccia e test automatici

L'applicazione presenta un'interfaccia conversazionale
realizzata mediante Streamlit.

Per ogni risposta vengono mostrati il risultato,
la modalità di interrogazione e il tempo di elaborazione.
Le risposte RAG includono il pannello "Fonti" con gli
estratti delle note citate.

Alla prima richiesta RAG di una sessione del browser
il database vettoriale viene aperto dal disco e il
modello di embedding viene caricato; entrambi vengono
riutilizzati per le richieste successive.

Per ogni risposta SQL è possibile mostrare anche la
query eseguita, attivando l'interruttore "Mostra la
query SQL sotto le risposte" nella finestra "?";
l'interruttore è spento di default.

La versione finale contiene 55 test automatici
realizzati mediante pytest.

| Componente | Test superati |
|---|---:|
| Comunicazione e validazione Ollama | 6/6 |
| RAG: documenti, indice, filtri, citazioni, assistente | 24/24 |
| Controllo ed esecuzione delle query SQL | 25/25 |
| Totale | 55/55 |

I test utilizzano dati sintetici e componenti simulati
(embedding deterministici al posto di BGE-M3 e risposte
del modello predefinite), senza richiedere l'accesso a
dati clinici reali né un'istanza attiva di Ollama.
I test del RAG costruiscono un vero indice ChromaDB
in una cartella temporanea.

## 12. Riproducibilità

Gli esperimenti della versione con database vettoriale
sono stati effettuati su Windows 11, utilizzando un
ambiente Python virtuale e una GPU NVIDIA GeForce
RTX 4060 Laptop per la costruzione dell'indice.

| Componente | Versione |
|---|---|
| Python | 3.13.7 |
| SQLite | 3.50.4 |
| Ollama | 0.40.22 |
| PyTorch | 2.15.0 (CUDA 13.2) |
| Sentence Transformers | 5.1.2 |
| Transformers | 4.57.1 |
| Hugging Face Hub | 0.36.2 |
| ChromaDB | 1.5.9 |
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
- Finestra di contesto: 4096 token (8192 per la
  risposta RAG)

Modello di embedding:

- BAAI/bge-m3
- Revisione: 5617a9f61b028005a4858fdac845db406aefb181
- Dimensione embedding: 1024
- Batch size: 32, lunghezza massima 512 token
- Dispositivo: GPU per l'indice, CPU per le domande

Database vettoriale:

- ChromaDB, collezione note_visite
- Distanza coseno, indice HNSW (ef_search 200)
- Telemetria disattivata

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

Le risposte RAG descrivono quanto scritto nelle 8 note
recuperate, non l'intero archivio: non sono stime di
frequenza né diagnosi cliniche confermate.

L'interpretazione di negazioni, sigle e riferimenti a
familiari è affidata a un modello di 4 miliardi di
parametri e può essere errata; le fonti mostrate
permettono di verificarla. Il controllo automatico
verifica che le citazioni esistano, non che ogni
affermazione sia effettivamente supportata dalla
nota citata.

Anche la ricerca ibrida non distingue le menzioni
negate: una formula ricorrente come "Non dolore
toracico" contiene gli stessi termini della ricerca
e, nelle note brevi, ottiene punteggi alti sia con
BM25 sia con gli embedding. Per un sintomo spesso
negato durante i controlli le 8 note recuperate
possono quindi essere tutte negazioni, e la risposta
descrive l'assenza del sintomo invece del modo in cui
viene descritto. Un possibile sviluppo è abbassare in
classifica le note in cui il termine cercato compare
solo dopo una negazione, con regole simili a NegEx,
disattivando il controllo quando è la domanda stessa
a essere negativa.

Il controllo dei filtri si basa su un elenco di radici
di parole: una condizione espressa con termini non
previsti viene ignorata e la ricerca avviene sull'intero
archivio.

Il mascheramento delle note è basato su regole e non
garantisce la rimozione di ogni dato identificativo
eventualmente presente nel testo libero.

La valutazione del retrieval usa come criterio di
pertinenza la presenza del termine cercato nella nota:
è una misura prudente, che non riconosce le note
pertinenti scritte con parole diverse. Lo stesso
criterio considera pertinenti anche le menzioni
negate, per cui P@k e MRR non misurano il limite
sulle negazioni descritto sopra.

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

Il percorso RAG utilizza un database vettoriale
ChromaDB con embedding BGE-M3 e ricerca ibrida con
BM25: sulle ricerche con termini clinici raggiunge una
Precision@8 del 96,88% sull'archivio completo e del
94,79% sul sottoinsieme di test. Il modello legge le
note recuperate e risponde citandole, e le fonti
mostrate rendono ogni risposta verificabile.

I risultati mostrano la fattibilità di un assistente
locale basato su un modello linguistico di dimensioni
contenute, utilizzando un'architettura modulare
e risorse computazionali accessibili.