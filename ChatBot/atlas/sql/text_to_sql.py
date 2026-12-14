"""Traduzione delle domande in query SQL tramite il modello locale.

COSA FA QUESTO FILE
Manda la domanda dell'utente al modello (Qwen3 4B, eseguito con Ollama) e
riceve indietro la query SQL che risponde a quella domanda.

Al modello si danno:
  - le istruzioni SYSTEM_SQL, cioè cosa contiene la tabella visite (presa da
    schema.py), le regole per scrivere la query e qualche esempio;
  - la domanda dell'utente.

Il modello risponde con un JSON di due campi, per esempio:

    {"sql": "SELECT COUNT(DISTINCT id_paziente) AS pazienti
             FROM visite WHERE ipertensione = 1",
     "descrizione": "Pazienti con ipertensione registrata"}

Questo file NON esegue la query: la restituisce e basta. Prima di arrivare al
database passerà dal controllo in query.py.
"""

from pydantic import BaseModel, ConfigDict

from ..llm import OllamaLLM
from .schema import descrivi_schema


class QuerySQL(BaseModel):
    """Forma che deve avere il JSON restituito dal modello.

    È una classe pydantic: descrive i campi e il loro tipo. Viene passata a
    Ollama, che costringe il modello a rispondere esattamente con questi due
    campi. Se la risposta non rispetta la forma, la lettura fallisce.
    """

    # extra="forbid": se il modello aggiunge altri campi, la risposta non è valida.
    model_config = ConfigDict(extra="forbid")

    # La query SQL. "str | None" vuol dire: un testo, oppure null quando la
    # domanda non si può risolvere (es. "Qual è il reddito medio?").
    sql: str | None

    # Etichetta mostrata nella risposta, per esempio "Pazienti ipertesi".
    # Il numero invece viene sempre dal database, mai dal modello.
    descrizione: str | None


# Istruzioni per il modello, uguali per ogni domanda. Contengono:
#   - la descrizione della tabella, generata da descrivi_schema() in schema.py;
#   - le regole per scrivere la query;
#   - quattro esempi di domanda e risposta, l'ultimo con una domanda da rifiutare.
# Le domande degli esempi sono diverse da quelle usate per la valutazione,
# altrimenti il modello vedrebbe già le risposte su cui viene misurato.
# La "f" davanti alle virgolette permette di inserire {descrivi_schema()}.
SYSTEM_SQL = f"""
Sei un assistente che traduce domande in italiano in query SQL
per SQLite sul dataset clinico WINCARE.

{descrivi_schema()}

Regole:
- Scrivi una sola SELECT sulla tabella visite.
- Restituisci soltanto risultati aggregati: COUNT, AVG, SUM, MIN, MAX.
- "Quanti pazienti" si calcola con COUNT(DISTINCT id_paziente).
- "Quante visite" si calcola con COUNT(*).
- Una condizione registrata si scrive colonna = 1, una condizione
  assente si scrive colonna = 0.
- L'anno della visita è substr(data_visita, 1, 4), da confrontare
  con un testo: substr(data_visita, 1, 4) = '2015'.
- Per i raggruppamenti usa GROUP BY e riporta anche la colonna
  del gruppo, per esempio SELECT sesso, COUNT(*) ... GROUP BY sesso.
- Per le percentuali non usare sottoquery: per esempio
  100.0 * AVG(tp_stat) oppure
  100.0 * SUM(CASE WHEN pas_mmhg > 140 THEN 1 ELSE 0 END) / COUNT(*).
- Dai alle colonne del risultato un alias breve in italiano.
- Non usare join, sottoquery, CTE o altre tabelle.
- Non restituire mai id_paziente né dati di singoli pazienti.
- Usa solo le colonne elencate sopra.

Il campo descrizione è una breve etichetta in italiano di ciò che
la query calcola, senza il risultato.

Se la domanda richiede informazioni assenti dalla tabella, dati
individuali o modifiche ai dati, restituisci sql e descrizione null.

Esempi:

Domanda: Quanti pazienti con insufficienza renale cronica sono stati visitati prima del 2015?
sql: SELECT COUNT(DISTINCT id_paziente) AS pazienti FROM visite WHERE insuff_renale_cronica = 1 AND substr(data_visita, 1, 4) < '2015'
descrizione: Pazienti con insufficienza renale cronica visitati prima del 2015

Domanda: Quante visite hanno una pressione sistolica superiore a 160 mmHg?
sql: SELECT COUNT(*) AS visite FROM visite WHERE pas_mmhg > 160
descrizione: Visite con pressione sistolica superiore a 160 mmHg

Domanda: Qual è il potassio medio per sesso nelle visite con terapia con ACE-inibitori?
sql: SELECT sesso, AVG(potassio) AS potassio_medio FROM visite WHERE tp_ace = 1 GROUP BY sesso
descrizione: Potassio medio per sesso nelle visite con terapia con ACE-inibitori

Domanda: Come si chiama il paziente più anziano?
sql: null
descrizione: null
"""


def genera_query(domanda: str, llm=None) -> QuerySQL | None:
    """Chiede al modello la query SQL per la domanda.

    Restituisce un oggetto QuerySQL (con .sql e .descrizione), oppure None se
    il modello dice che la domanda non si può risolvere.
    Il parametro llm serve ai test, per usare un modello finto.
    """
    if llm is None:
        llm = OllamaLLM()

    # Chiamata al modello. Si passano: le istruzioni, la domanda e la forma
    # del JSON atteso. Si riceve un dizionario Python, es. {"sql": ..., "descrizione": ...}.
    dati = llm.genera_json(SYSTEM_SQL, domanda, QuerySQL)

    # Si trasforma il dizionario in un oggetto QuerySQL, controllando i tipi.
    risposta = QuerySQL.model_validate(dati)

    # Domanda non risolvibile. A volte il modello, invece del valore null,
    # scrive la parola "null" tra virgolette: si trattano allo stesso modo.
    if not risposta.sql or risposta.sql.strip().lower() in ("", "null"):
        return None

    # Il chiamante dovrà passare risposta.sql a esegui_query (query.py),
    # che la controlla prima di eseguirla.
    return risposta
