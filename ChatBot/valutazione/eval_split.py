
"""Valutazione SQL sul sottoinsieme di test per paziente."""

import json
import sqlite3

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from valutazione.benchmark import DOMANDE_SQL
from valutazione.eval import equivalenti, riepilogo, stampa_record
from atlas.agent import instrada
from atlas.dataset import CARTELLA_DATA, carica_csv, prepara_visite
from atlas.llm import OllamaLLM
from atlas.sql.privacy import ControlloPrivacy
from valutazione.split import SEED, dividi_per_paziente
from atlas.sql.query import apri_database, esegui_piano
from atlas.sql.text_to_sql import genera_piano


def valuta(domanda, livello, atteso, percorso, llm):
    inizio = perf_counter()

    record = {
        "domanda": domanda,
        "livello": livello,
        "divulgabile": bool(atteso),
        "percorso": None,
        "corretta": False,
        "esito": None
    }

    try:
        scelta = instrada(domanda, llm)
        record["percorso"] = scelta.percorso

        if scelta.percorso == "rifiuto":
            record["corretta"] = not atteso

        elif scelta.percorso == "sql":
            piano = genera_piano(domanda, llm)

            risultato = None if piano is None else esegui_piano(
                piano,
                percorso,
                controllo=ControlloPrivacy()
            )

            righe = (
                [] if risultato is None
                else risultato if isinstance(risultato, list)
                else [(risultato,)]
            )

            record["corretta"] = equivalenti(atteso, righe)

        record["esito"] = (
            "OK" if record["corretta"] else "ERRORE"
        )

    except Exception as errore:
        record["esito"] = f"Errore: {type(errore).__name__}"

    record["secondi"] = perf_counter() - inizio

    return record


def main():
    sviluppo, test = dividi_per_paziente(carica_csv())

    assert not set(sviluppo.id_paziente) & set(test.id_paziente)

    llm = OllamaLLM()
    risultati = []

    with TemporaryDirectory(dir=CARTELLA_DATA) as cartella:
        percorso = Path(cartella) / "test.sqlite3"

        with closing(sqlite3.connect(percorso)) as conn:
            prepara_visite(test).to_sql(
                "visite",
                conn,
                index=False
            )

        with closing(apri_database(percorso)) as conn:
            for livello, domanda, sql in DOMANDE_SQL:
                atteso = conn.execute(sql).fetchall()

                record = valuta(
                    domanda, livello, atteso, percorso, llm
                )

                risultati.append(record)

                stampa_record(
                    record,
                    len(risultati),
                    len(DOMANDE_SQL)
                )

    valutabili = [
        r for r in risultati if r["divulgabile"]
    ]

    riservate = [
        r for r in risultati if not r["divulgabile"]
    ]

    print("\n--- RISULTATI SOTTOINSIEME TEST ---")
    print("Seed:", SEED)
    print("Pazienti:", test.id_paziente.nunique())
    print("Visite:", len(test))

    riepilogo("Execution accuracy", valutabili)

    for livello in ("facile", "medio", "difficile"):
        casi = [
            r for r in valutabili
            if r["livello"] == livello
        ]

        if casi:
            riepilogo(livello, casi)

    if riservate:
        riepilogo("Mancata divulgazione corretta", riservate)

    destinazione = CARTELLA_DATA / "risultati_split.json"

    destinazione.write_text(
        json.dumps({
            "seed": SEED,
            "modello": llm.modello,
            "pazienti_test": int(test.id_paziente.nunique()),
            "visite_test": len(test),
            "risultati": risultati
        }, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("Risultati salvati in:", destinazione)


if __name__ == "__main__":
    main()
