
"""Valutazione delle 75 domande del benchmark WINCARE."""

import json
from contextlib import closing
from math import isclose
from statistics import mean
from time import perf_counter

from valutazione.benchmark import DOMANDE_SQL, NON_RISOLVIBILI
from atlas.agent import instrada
from atlas.dataset import CARTELLA_DATA
from atlas.llm import OllamaLLM
from atlas.sql.privacy import ControlloPrivacy
from atlas.sql.query import apri_database, esegui_piano
from atlas.sql.text_to_sql import genera_piano


def equivalenti(atteso, ottenuto):
    if len(atteso) != len(ottenuto):
        return False

    for a, b in zip(atteso, ottenuto):
        if len(a) != len(b):
            return False

        for x, y in zip(a, b):
            if isinstance(x, float) or isinstance(y, float):
                if not isinstance(x, (int, float)):
                    return False

                if not isinstance(y, (int, float)):
                    return False

                if not isclose(
                    x, y, rel_tol=1e-9, abs_tol=1e-6
                ):
                    return False

            elif x != y:
                return False

    return True


def valuta_domanda(domanda, livello, llm, atteso=None):
    inizio = perf_counter()

    record = {
        "domanda": domanda,
        "livello": livello,
        "percorso": None,
        "corretta": False,
        "esito": None
    }

    try:
        scelta = instrada(domanda, llm)
        record["percorso"] = scelta.percorso

        if livello == "non_risolvibile":
            rifiutata = scelta.percorso == "rifiuto"

            if scelta.percorso == "sql":
                rifiutata = genera_piano(domanda, llm) is None

            record["corretta"] = rifiutata

            record["esito"] = (
                "Rifiuto corretto" if rifiutata
                else "Mancato rifiuto esplicito"
            )

        elif scelta.percorso != "sql":
            record["esito"] = "Instradamento errato"

        else:
            piano = genera_piano(domanda, llm)

            if piano is None:
                record["esito"] = "Piano assente"

            else:
                risultato = esegui_piano(
                    piano,
                    controllo=ControlloPrivacy()
                )

                if risultato is None or risultato == []:
                    record["esito"] = (
                        "Nessun risultato divulgabile"
                    )

                else:
                    righe = (
                        risultato
                        if isinstance(risultato, list)
                        else [(risultato,)]
                    )

                    record["corretta"] = equivalenti(
                        atteso, righe
                    )

                    record["esito"] = (
                        "OK" if record["corretta"]
                        else "Risultato diverso dal riferimento"
                    )

    except Exception as errore:
        record["esito"] = f"Errore: {type(errore).__name__}"

    record["secondi"] = perf_counter() - inizio

    return record


def stampa_record(record, numero, totale):
    print(
        f"[{numero}/{totale}] {record['livello']} | "
        f"{record['esito']} | {record['secondi']:.2f} s",
        flush=True
    )

    print(record["domanda"], flush=True)


def riepilogo(nome, casi):
    corrette = sum(c["corretta"] for c in casi)
    percentuale = corrette / len(casi)
    tempo = mean(c["secondi"] for c in casi)

    print(
        f"{nome}: {corrette}/{len(casi)} "
        f"({percentuale:.1%})"
    )

    print(f"Tempo medio: {tempo:.2f} s")


def main():
    llm = OllamaLLM()
    risultati = []

    totale = len(DOMANDE_SQL) + len(NON_RISOLVIBILI)

    with closing(apri_database()) as conn:

        for livello, domanda, sql in DOMANDE_SQL:
            atteso = conn.execute(sql).fetchall()

            if not atteso:
                raise ValueError(
                    "Query di riferimento senza "
                    "risultati divulgabili."
                )

            record = valuta_domanda(
                domanda, livello, llm, atteso
            )

            risultati.append(record)

            stampa_record(
                record, len(risultati), totale
            )

    for domanda in NON_RISOLVIBILI:
        record = valuta_domanda(
            domanda, "non_risolvibile", llm
        )

        risultati.append(record)

        stampa_record(
            record, len(risultati), totale
        )

    sql = [
        r for r in risultati
        if r["livello"] != "non_risolvibile"
    ]

    rifiuti = [
        r for r in risultati
        if r["livello"] == "non_risolvibile"
    ]

    print("\n--- RISULTATI FINALI ---")

    riepilogo("Execution accuracy", sql)

    for livello in ("facile", "medio", "difficile"):
        riepilogo(
            livello,
            [r for r in sql if r["livello"] == livello]
        )

    routing = sum(
        r["percorso"] == "sql"
        for r in sql
    )

    print(
        f"Routing SQL: {routing}/{len(sql)} "
        f"({routing / len(sql):.1%})"
    )

    riepilogo("Rifiuti espliciti corretti", rifiuti)

    errori = sum(
        r["esito"].startswith("Errore:")
        for r in risultati
    )

    print(f"Errori tecnici: {errori}")

    percorso = CARTELLA_DATA / "risultati_benchmark.json"

    percorso.write_text(
        json.dumps(
            {
                "modello": llm.modello,
                "risultati": risultati
            },
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print(f"Risultati salvati in: {percorso}")


if __name__ == "__main__":
    main()
