"""Controllo ed esecuzione delle query SQL scritte dal modello.

COSA FA QUESTO FILE
Il modello (Qwen) scrive una query SQL a partire dalla domanda dell'utente.
Non ci si può fidare ciecamente: potrebbe chiedere dati di un singolo paziente
o un gruppo troppo piccolo. Per questo, prima di eseguirla, la query passa da
controlla_query(), che:
  1. la rifiuta se non rispetta le regole (una sola SELECT, solo la tabella
     visite, solo risultati aggregati come conteggi e medie...);
  2. le aggiunge la soglia: ogni risultato deve riguardare almeno 10 pazienti.
Poi esegui_query() la esegue sul database, aperto in sola lettura.

ESEMPIO
La query scritta dal modello:

    SELECT sesso, AVG(bmi) FROM visite WHERE diabete = 1 GROUP BY sesso

viene eseguita così, con le parti aggiunte da questo file:

    SELECT sesso, AVG(bmi) FROM visite
    WHERE diabete = 1 AND NOT sesso IS NULL                     <- aggiunto
    GROUP BY sesso
    HAVING COUNT(DISTINCT id_paziente) >= 10                    <- aggiunto
       AND COUNT(DISTINCT CASE WHEN NOT bmi IS NULL
                          THEN id_paziente END) >= 10           <- aggiunto

COME VIENE LETTA LA QUERY (sqlglot)
Controllare la query come semplice testo sarebbe fragile: basta uno spazio o
una maiuscola diversa per sfuggire a un controllo. Si usa quindi la libreria
sqlglot, che legge la query e la trasforma in un albero: ogni pezzo della
query diventa un "nodo" con un tipo preciso. Per la query dell'esempio:

    Select                         <- la query intera
    ├── sesso          (Column)    <- colonne del risultato
    ├── AVG(bmi)       (Avg)
    ├── FROM visite    (Table)
    ├── WHERE diabete = 1
    └── GROUP BY sesso

I tipi di nodo si trovano in sqlglot.exp: exp.Select (una SELECT),
exp.Column (una colonna), exp.Table (una tabella), exp.AggFunc (qualsiasi
aggregato: COUNT, AVG, SUM, MIN, MAX), exp.Func (qualsiasi funzione) e così via.
Le operazioni usate in questo file sono poche:
  - query.find_all(exp.Column)  -> tutti i nodi di quel tipo, a ogni livello;
  - query.find(exp.Join)        -> il primo nodo di quel tipo, o None;
  - query.expressions           -> le colonne scritte dopo SELECT;
  - query.args.get("group")     -> una parte della query (qui il GROUP BY);
  - nodo.unalias()              -> "AVG(bmi) AS media" diventa "AVG(bmi)";
  - query.sql(dialect="sqlite") -> l'albero torna testo SQL.
"""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from ..dataset import PERCORSO_DB
from .schema import COLONNE


# Ogni risultato mostrato deve riguardare almeno 10 pazienti diversi.
SOGLIA_PRIVACY = 10

# Le uniche funzioni che la query può usare.
# - Aggregati: COUNT, AVG, SUM, MIN, MAX.
# - Funzioni di calcolo: SUBSTR (per l'anno), ROUND, CAST, ABS, COALESCE,
#   NULLIF, CASE WHEN e IF (per le percentuali).
# Tutte le altre vengono rifiutate. Per esempio GROUP_CONCAT metterebbe in un
# unico testo i valori di tutti i pazienti, cioè dati individuali.
FUNZIONI_AMMESSE = (
    exp.Count, exp.Avg, exp.Sum, exp.Min, exp.Max,
    exp.Substring, exp.Round, exp.Cast, exp.Abs,
    exp.Coalesce, exp.Nullif, exp.Case, exp.If
)


class QueryNonConsentita(ValueError):
    """Errore sollevato quando la query viola una regola: non viene eseguita."""


@dataclass
class RisultatoSQL:
    """Quello che esegui_query() restituisce a chi la chiama."""

    query: str              # la query davvero eseguita, con le parti aggiunte
    colonne: list[str]      # i nomi delle colonne del risultato
    righe: list[tuple]      # le righe del risultato, es. [("F", 27.4), ("M", 28.1)]
    aggregate: list[bool]   # per ogni colonna: True se è un valore calcolato
                            # (es. AVG(bmi)), False se è il nome di un gruppo
                            # (es. sesso). Serve a scrivere la risposta.


def apri_database(percorso=PERCORSO_DB):
    """Apre il database in sola lettura: nessuna query può modificarlo."""
    # "?mode=ro" (read only) apre il file in sola lettura.
    uri = Path(percorso).resolve().as_uri() + "?mode=ro"

    conn = sqlite3.connect(uri, uri=True)

    # Seconda protezione: SQLite rifiuta qualsiasi istruzione che scrive.
    conn.execute("PRAGMA query_only = ON")

    return conn


def _leggi(sql):
    """Legge il testo SQL e restituisce il suo albero. Accetta solo una SELECT."""
    try:
        # Se il testo contiene più istruzioni separate da ";",
        # sqlglot restituisce un albero per ciascuna.
        istruzioni = [
            i for i in sqlglot.parse(sql, read="sqlite")
            if i is not None
        ]
    except SqlglotError as errore:
        # Il testo non è SQL valido.
        raise QueryNonConsentita("Query SQL non valida.") from errore

    # Deve esserci una sola istruzione, e deve essere una SELECT.
    # Così vengono rifiutati DELETE, UPDATE, DROP, PRAGMA, ATTACH... e anche
    # i trucchi del tipo "SELECT ...; DROP TABLE visite".
    if len(istruzioni) != 1 or not isinstance(istruzioni[0], exp.Select):
        raise QueryNonConsentita("È ammessa una sola SELECT.")

    return istruzioni[0]


def _controlla_struttura(query):
    """La query deve essere semplice: una tabella sola e nessuna query annidata."""

    # Niente CTE, cioè "WITH nome AS (SELECT ...) SELECT ...".
    if query.args.get("with_"):
        raise QueryNonConsentita("Le CTE non sono ammesse.")

    # Niente sottoquery, cioè una SELECT dentro un'altra, come in
    # "WHERE id_paziente IN (SELECT ...)". find_all trova anche la SELECT
    # principale, quindi si cercano le SELECT diverse da quella.
    if any(s is not query for s in query.find_all(exp.Select)):
        raise QueryNonConsentita("Le sottoquery non sono ammesse.")

    # Niente JOIN (unione di tabelle) e niente funzioni con OVER (...),
    # che calcolano un valore per ogni riga invece che uno per gruppo.
    if query.find(exp.Join, exp.Window):
        raise QueryNonConsentita("Join e funzioni finestra non sono ammessi.")

    # Si legge una sola tabella, e deve chiamarsi visite.
    # args.get("db") è il prefisso del database, come "main" in "main.visite".
    tabelle = list(query.find_all(exp.Table))

    if len(tabelle) != 1 or tabelle[0].name != "visite" or tabelle[0].args.get("db"):
        raise QueryNonConsentita("È consultabile solo la tabella visite.")

    # Ogni funzione usata deve essere tra quelle ammesse.
    for funzione in query.find_all(exp.Func):
        # sqlglot considera "funzioni" anche AND e OR (exp.Connector):
        # sono semplici operatori, quindi si saltano.
        if isinstance(funzione, exp.Connector):
            continue

        if not isinstance(funzione, FUNZIONI_AMMESSE):
            raise QueryNonConsentita(
                f"Funzione non ammessa: {funzione.sql(dialect='sqlite')}"
            )


def _controlla_colonne(query, alias):
    """Si possono usare solo le colonne elencate in schema.py."""
    for colonna in query.find_all(exp.Column):
        # Una colonna scritta come "altra_tabella.colonna" non è ammessa.
        if colonna.table and colonna.table != "visite":
            raise QueryNonConsentita("Riferimento a una tabella non ammessa.")

        # Il nome deve essere una colonna nota, oppure un alias, cioè un nome
        # dato nella SELECT con AS (es. "COUNT(*) AS visite") e poi richiamato
        # più avanti, come in "ORDER BY visite".
        if colonna.name not in COLONNE and colonna.name not in alias:
            raise QueryNonConsentita(f"Colonna non disponibile: {colonna.name}")

        # id_paziente serve solo per contare i pazienti: deve stare dentro un
        # COUNT. Altrimenti, per esempio con MIN(id_paziente), la risposta
        # mostrerebbe il codice di un paziente.
        # find_ancestor cerca, risalendo l'albero, l'aggregato che contiene la colonna.
        if colonna.name == "id_paziente":
            if not isinstance(colonna.find_ancestor(exp.AggFunc), exp.Count):
                raise QueryNonConsentita("id_paziente si usa solo dentro COUNT.")

    # L'asterisco va bene solo in COUNT(*). "SELECT *" restituirebbe le visite
    # una per una. stella.parent è il nodo che contiene l'asterisco.
    for stella in query.find_all(exp.Star):
        if not isinstance(stella.parent, exp.Count):
            raise QueryNonConsentita("SELECT * non è ammessa.")


def _gruppi(query):
    """Restituisce le espressioni del GROUP BY, scritte sempre per esteso.

    In SQL lo stesso raggruppamento si può scrivere in tre modi:
        GROUP BY substr(data_visita, 1, 4)    <- per esteso
        GROUP BY anno                         <- con l'alias dato nella SELECT
        GROUP BY 1                            <- con il numero della colonna
    Per i controlli successivi servono tutti per esteso, quindi qui l'alias e
    il numero vengono sostituiti con l'espressione a cui si riferiscono.
    """
    gruppo = query.args.get("group")

    # Nessun GROUP BY: nessun gruppo.
    if gruppo is None:
        return []

    selezione = query.expressions          # le colonne scritte dopo SELECT
    per_alias = {                          # alias -> espressione, es. "anno" -> substr(...)
        e.alias: e.unalias() for e in selezione if e.alias
    }
    risolti = []

    for chiave in gruppo.expressions:
        # Caso "GROUP BY 1": si prende la prima colonna della SELECT
        # (in Python gli indici partono da 0, quindi si toglie 1).
        if isinstance(chiave, exp.Literal) and chiave.is_int:
            indice = int(chiave.this) - 1

            if not 0 <= indice < len(selezione):
                raise QueryNonConsentita("GROUP BY non valido.")

            chiave = selezione[indice].unalias()

        # Caso "GROUP BY anno": si prende l'espressione che ha quell'alias.
        elif isinstance(chiave, exp.Column) and chiave.name in per_alias:
            chiave = per_alias[chiave.name]

        # Caso per esteso: la chiave resta com'è.
        risolti.append(chiave)

    return risolti


def _controlla_aggregazione(query, gruppi):
    """Il risultato deve contenere solo valori calcolati sui gruppi, mai visite singole."""

    # Almeno una colonna del risultato deve essere un aggregato (COUNT, AVG...).
    # "SELECT sesso FROM visite", senza aggregati, mostrerebbe una riga per visita.
    if not any(e.find(exp.AggFunc) for e in query.expressions):
        raise QueryNonConsentita("Sono ammessi solo risultati aggregati.")

    # Ogni colonna della SELECT deve essere:
    #   - un aggregato, come COUNT(*) o AVG(bmi);
    #   - oppure una costante, come 100.0;
    #   - oppure una chiave del GROUP BY, come sesso in "GROUP BY sesso".
    # Esempio rifiutato: "SELECT sesso, pas_mmhg, COUNT(*) ... GROUP BY sesso",
    # perché pas_mmhg non è né aggregata né un gruppo.
    for espressione in query.expressions:
        corpo = espressione.unalias()

        if corpo.find(exp.AggFunc) or not corpo.find(exp.Column):
            continue

        if not any(corpo == g for g in gruppi):
            raise QueryNonConsentita(
                "Ogni colonna non aggregata deve comparire nel GROUP BY."
            )


def _condizioni_soglia(query):
    """Prepara le condizioni da aggiungere all'HAVING per la soglia di 10 pazienti.

    L'HAVING filtra i gruppi dopo il calcolo: un gruppo che non rispetta la
    condizione sparisce dal risultato.

    Le condizioni sono di due tipi:
    1. ogni gruppo deve contenere almeno 10 pazienti diversi:
           COUNT(DISTINCT id_paziente) >= 10
    2. per ogni media (o somma, minimo, massimo) su una colonna, almeno 10
       pazienti devono avere quel valore registrato:
           COUNT(DISTINCT CASE WHEN bmi IS NOT NULL THEN id_paziente END) >= 10
       La seconda serve perché AVG ignora i valori mancanti: in un gruppo di 10
       pazienti, se solo 2 hanno il BMI registrato, la media del BMI
       rivelerebbe il valore di quei 2 pazienti.
    """
    # Condizione 1, sempre presente.
    condizioni = [f"COUNT(DISTINCT id_paziente) >= {SOGLIA_PRIVACY}"]

    # Per non scrivere due volte la stessa condizione (es. AVG(bmi) e MAX(bmi)).
    visti = set()

    # Condizione 2: una per ogni aggregato presente nella query.
    for aggregato in query.find_all(exp.AggFunc):
        # L'argomento è ciò che sta tra parentesi: in AVG(bmi) è bmi.
        argomento = aggregato.this

        # In COUNT(DISTINCT x) l'argomento è x.
        if isinstance(argomento, exp.Distinct) and len(argomento.expressions) == 1:
            argomento = argomento.expressions[0]

        # COUNT(*) conta le righe: basta già la condizione 1.
        if argomento is None or isinstance(argomento, (exp.Star, exp.Distinct)):
            continue

        # COUNT(DISTINCT id_paziente) coincide con la condizione 1.
        if isinstance(argomento, exp.Column) and argomento.name == "id_paziente":
            continue

        testo = argomento.sql(dialect="sqlite")

        if testo not in visti:
            visti.add(testo)
            condizioni.append(
                f"COUNT(DISTINCT CASE WHEN {testo} IS NOT NULL "
                f"THEN id_paziente END) >= {SOGLIA_PRIVACY}"
            )

    return condizioni


def controlla_query(sql: str) -> str:
    """Controlla la query del modello e la restituisce pronta da eseguire.

    Se una regola non è rispettata solleva QueryNonConsentita e la query non
    viene eseguita. Altrimenti restituisce la query con la soglia di pazienti.
    """
    # Passo 1: dal testo all'albero; si accetta una sola SELECT.
    query = _leggi(sql)

    # Passo 2: una tabella sola, nessuna query annidata, solo funzioni ammesse.
    _controlla_struttura(query)

    # Passo 3: solo colonne note; id_paziente solo dentro COUNT.
    alias = {e.alias for e in query.expressions if e.alias}
    _controlla_colonne(query, alias)

    # Passo 4: solo risultati aggregati, eventualmente divisi in gruppi.
    gruppi = _gruppi(query)
    _controlla_aggregazione(query, gruppi)

    # Passo 5: si aggiungono le condizioni. Vanno preparate PRIMA di modificare
    # la query: altrimenti i COUNT aggiunti qui verrebbero letti come aggregati
    # del modello e si aggiungerebbero condizioni inutili.
    condizioni = _condizioni_soglia(query)

    # Per ogni gruppo si aggiunge al WHERE "AND NOT chiave IS NULL": le visite
    # senza quel valore (per esempio senza sesso registrato) non formano un
    # gruppo "vuoto" nel risultato.
    # append=True aggiunge la condizione con AND a quelle già presenti;
    # copy=False modifica direttamente l'albero, senza crearne una copia.
    for chiave in gruppi:
        query = query.where(
            exp.Not(this=exp.Is(this=chiave.copy(), expression=exp.Null())),
            append=True, copy=False
        )

    # Le condizioni della soglia vanno nell'HAVING, unite con AND tra loro e
    # con l'eventuale HAVING scritto dal modello.
    query = query.having(
        " AND ".join(condizioni), dialect="sqlite", append=True, copy=False
    )

    # L'albero modificato torna testo SQL, pronto per SQLite.
    return query.sql(dialect="sqlite")


def esegui_query(sql: str, percorso=PERCORSO_DB) -> RisultatoSQL:
    """Controlla la query e, se è consentita, la esegue in sola lettura."""
    # Se la query non è consentita, controlla_query solleva un errore e
    # si esce subito da qui: il database non viene nemmeno aperto.
    query = controlla_query(sql)

    with closing(apri_database(percorso)) as conn:
        cursore = conn.execute(query)
        colonne = [d[0] for d in cursore.description]   # nomi delle colonne
        righe = cursore.fetchall()                       # tutte le righe

    # Per ogni colonna si annota se è un valore calcolato (contiene un
    # aggregato) o il nome di un gruppo: wincare.py lo usa per scrivere la
    # risposta, per esempio "- F: 27.46".
    aggregate = [bool(e.find(exp.AggFunc)) for e in _leggi(query).expressions]

    return RisultatoSQL(query, colonne, righe, aggregate)
