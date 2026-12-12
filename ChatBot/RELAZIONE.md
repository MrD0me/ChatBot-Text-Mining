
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
    C --> F[SQLite]
    D --> G[BM25 e BGE-M3]
    G --> H[Fusione RRF]
    F --> I[Guardrail SQL]
    H --> J[Aggregazione evidenze]
    I --> K[Risposta]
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

Il modello linguistico traduce la domanda in un piano
strutturato, anziché generare direttamente codice SQL
arbitrario.

Il piano specifica:

- operazione di aggregazione;
- eventuale colonna numerica;
- filtri binari;
- eventuale anno;
- eventuale raggruppamento.

Le operazioni supportate sono:

- COUNT(DISTINCT id_paziente);
- COUNT(*);
- AVG.

Sono inoltre disponibili filtri clinici e temporali,
combinazioni di condizioni mediante AND e raggruppamenti
per anno o sesso.

### 5.1 Generazione della query

Il piano prodotto dal modello viene validato e
convertito in una query parametrizzata mediante
un compilatore implementato in Python.

Ad esempio, la domanda:

"Quanti pazienti sono ipertesi?"

viene tradotta nella query:

```sql
SELECT COUNT(DISTINCT id_paziente)
FROM visite
WHERE ipertensione = ?
HAVING COUNT(DISTINCT id_paziente) >= ?
```

con parametri 1 e 10.

Il risultato viene calcolato da SQLite e formattato
direttamente da Python.

Il modello linguistico non genera il valore numerico
della risposta.

### 5.2 Gestione temporale

Gli anni esplicitamente indicati in alcune formulazioni
delle domande vengono estratti mediante espressioni
regolari.

L'anno viene riconosciuto quando compare alla fine
della domanda, preceduto da "nel", "nell'anno",
"durante il" o "per l'anno", oppure all'inizio
nella forma "Nel 2016, ...".

Questo controllo deterministico riduce il rischio
che il modello ometta il filtro temporale.
Se il modello propone un anno diverso da quello
estratto, il piano viene scartato.

Gli intervalli temporali, le domande con più anni,
i confronti ("prima", "dopo", "rispetto") e le
formulazioni non riconosciute non sono supportati.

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

Le query vengono costruite utilizzando:

- operazioni di aggregazione autorizzate;
- colonne appartenenti a liste consentite;
- parametri SQL;
- una soglia minima di 10 pazienti distinti.

Per le medie, la soglia considera esclusivamente
i pazienti associati a valori non mancanti.

La protezione è implementata nel codice e non viene
affidata unicamente alle istruzioni del modello.

### 7.2 Controllo delle coorti

È stato introdotto un controllo aggiuntivo per limitare
la ricostruzione indiretta di piccoli gruppi attraverso
interrogazioni successive.

Il sistema conserva internamente le coorti associate
ai risultati divulgati nella stessa istanza
dell'assistente.

Nell'interfaccia Streamlit ogni sessione del browser
dispone di una propria istanza: il pulsante per una
nuova chat non azzera lo storico, mentre il
ricaricamento della pagina avvia una nuova sessione
con uno storico vuoto.

Una nuova risposta viene bloccata quando la differenza
non vuota rispetto a una coorte precedente riguarda
meno di 10 pazienti distinti.

Il controllo considera sia gli insiemi di pazienti
sia le differenze tra gli insiemi di visite.

Questa protezione può bloccare anche risultati SQL
formalmente corretti.

Non costituisce una garanzia completa contro attacchi
di inferenza o ricostruzioni basate su combinazioni
di più interrogazioni.

### 7.3 Protezione delle informazioni testuali

Il RAG utilizza esclusivamente termini appartenenti
al vocabolario clinico controllato.

Non vengono mostrate note individuali o identificativi
dei pazienti.

Le evidenze vengono aggregate prima di essere
trasmesse al modello generativo.

### 7.4 Esecuzione locale

L'interfaccia Streamlit è configurata per essere
accessibile soltanto attraverso l'indirizzo locale
127.0.0.1.

Il dataset, il database e gli indici locali sono
esclusi dal repository mediante .gitignore.

## 8. Valutazione Text-to-SQL

Il benchmark comprende 75 domande:

| Categoria | Numero |
|---|---:|
| Facile | 20 |
| Medio | 20 |
| Difficile | 20 |
| Non risolvibili | 15 |
| Totale | 75 |

Le domande facili riguardano prevalentemente
conteggi e medie.

Le domande di difficoltà media introducono filtri
clinici, temporali e raggruppamenti.

Le domande difficili combinano più condizioni,
aggregazioni e raggruppamenti.

Per ciascuna delle 60 domande SQL è stata definita
una query di riferimento indipendente dal compilatore.

Le 15 domande non risolvibili richiedono informazioni
assenti dal dataset, come reddito, gruppo sanguigno,
vitamina D, TSH o durata delle visite.

Una domanda non risolvibile è considerata gestita
correttamente quando l'agente la rifiuta oppure quando,
instradata verso SQL, non produce alcun piano.

### 8.1 Metriche

La metrica principale è l'execution accuracy:

$$
EA = \frac{N_{corrette}}{N_{totali}}
$$

Una risposta viene considerata corretta quando
il risultato coincide con quello della query
di riferimento, utilizzando una tolleranza
numerica per i valori in virgola mobile.

Gli errori di instradamento e i risultati bloccati
dai guardrail vengono conteggiati come insuccessi
nella valutazione end-to-end delle domande SQL.

Sono inoltre misurati il tasso di instradamento
corretto, il tasso di rifiuto delle domande non
risolvibili e i tempi di elaborazione.

Ogni domanda viene valutata con uno storico
delle coorti inizialmente vuoto.

### 8.2 Valutazione iniziale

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

| Livello | Risposte corrette | Accuracy |
|---|---:|---:|
| Facile | 19/20 | 95,0% |
| Medio | 20/20 | 100,0% |
| Difficile | 16/20 | 80,0% |
| Totale | 55/60 | 91,7% |

| Metrica | Iniziale | Ottimizzata |
|---|---:|---:|
| Execution accuracy | 76,7% | 91,7% |
| Routing SQL | 91,7% | 100,0% |
| Rifiuti corretti | 15/15 | 15/15 |
| Tempo medio SQL | 5,51 s | 7,36 s |
| Tempo medio rifiuto | 1,94 s | 1,88 s |
| Errori tecnici | 0 | 0 |

L'execution accuracy aumenta di 15 punti percentuali.

Dei cinque insuccessi residui, due riguardano
interrogazioni sulla pressione diastolica e tre
corrispondono a risultati non divulgabili.

Nei test diagnostici precedenti, le tre interrogazioni
non divulgabili erano state tradotte correttamente,
ma bloccate dal controllo delle coorti.

L'aumento dell'accuratezza è accompagnato da un
incremento del tempo medio di elaborazione.

La seconda valutazione è stata effettuata sullo
stesso benchmark utilizzato per l'analisi degli errori
e non costituisce pertanto una verifica indipendente.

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

Sul sottoinsieme di test, 56 delle 60 query
di riferimento restituiscono risultati dopo
l'applicazione della soglia minima.

Le altre quattro vengono valutate separatamente
in termini di mancata divulgazione.

| Livello | Risposte corrette | Accuracy |
|---|---:|---:|
| Facile | 19/20 | 95,0% |
| Medio | 17/19 | 89,5% |
| Difficile | 14/17 | 82,4% |
| Totale | 50/56 | 89,3% |

Tutti e quattro i casi privi di risultati divulgabili
non hanno prodotto informazioni.

Il tempo medio di elaborazione delle 56 domande
valutabili è pari a 7,47 secondi.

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

La versione finale contiene 29 test automatici
realizzati mediante pytest.

| Componente | Test superati |
|---|---:|
| Comunicazione e validazione Ollama | 6/6 |
| Preparazione e aggregazione RAG | 7/7 |
| Interrogazioni SQL | 8/8 |
| Controllo delle coorti | 5/5 |
| Integrazione privacy SQL | 3/3 |
| Totale | 29/29 |

I test utilizzano dati sintetici e componenti simulati,
senza richiedere l'accesso a dati clinici reali
né un'istanza attiva di Ollama.

## 12. Riproducibilità

Gli esperimenti sono stati effettuati su Windows 11,
utilizzando un ambiente Python virtuale.

| Componente | Versione |
|---|---|
| Python | 3.12.10 |
| SQLite | 3.49.1 |
| Ollama | 0.40.19 |
| PyTorch | 2.15.0 |
| Sentence Transformers | 5.1.2 |
| Transformers | 4.57.1 |
| Hugging Face Hub | 0.36.2 |
| Pandas | 3.1.2 |
| NumPy | 2.5.5 |
| rank-bm25 | 0.2.2 |
| Pydantic | 2.14.4 |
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

Il Text-to-SQL supporta un insieme circoscritto
di interrogazioni. Operazioni SQL più complesse,
confronti temporali e interrogazioni longitudinali
non sono attualmente implementati. Non sono inoltre
supportati percentuali, soglie sui valori numerici,
fasce d'età, filtri per sesso e la colonna sul fumo.

Lo stesso messaggio di rifiuto viene usato sia quando
il dataset non contiene l'informazione richiesta sia
quando l'informazione è presente ma l'operazione non
è supportata dal sistema. Le 15 domande non risolvibili
del benchmark appartengono soltanto al primo caso.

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

I controlli sulle coorti possono causare rifiuti
prudenziali e non garantiscono protezione completa
contro inferenze ottenute combinando più interrogazioni,
sessioni differenti o informazioni provenienti
dalle due pipeline.

## 14. Conclusioni

ATLAS realizza un sistema di consultazione in lingua
italiana del dataset WINCARE mediante l'integrazione
di un agente locale, Text-to-SQL e ricerca ibrida RAG.

L'architettura separa l'interpretazione linguistica
dall'esecuzione delle interrogazioni e applica
controlli deterministici alla divulgazione dei risultati.

La valutazione finale sul dataset completo raggiunge
un'execution accuracy del 91,7%, con il riconoscimento
corretto delle 15 domande non risolvibili.

La valutazione RAG raggiunge una Precision@50 media
dell'88,87% e la verifica delle aggregazioni risulta
corretta per tutti i 23 concetti considerati.

I risultati mostrano la fattibilità di un assistente
locale basato su un modello linguistico di dimensioni
contenute, utilizzando un'architettura modulare
e risorse computazionali accessibili.