
"""Valutazione del retrieval e delle evidenze RAG."""

import argparse
import re

from statistics import mean
from time import perf_counter

from atlas.dataset import carica_csv
from atlas.rag.note import VOCABOLARIO
from atlas.rag.note_index import IndiceNote
from atlas.rag.note_search import recupera_evidenze
from valutazione.split import SEED, dividi_per_paziente
from atlas.sql.query import SOGLIA_PRIVACY


def contiene(note, concetto):
    return note["testo_indice"].str.contains(
        rf"\b{re.escape(concetto)}\b",
        case=False,
        regex=True,
        na=False
    )


def main(split=False):
    note = None

    if split:
        sviluppo, test = dividi_per_paziente(carica_csv())

        assert not (
            set(sviluppo.id_paziente)
            & set(test.id_paziente)
        )

        note = test.loc[
            test["nota_clinica"].notna(),
            ["id_paziente", "nota_clinica"]
        ].copy()

        print("Seed:", SEED)
        print("Pazienti test:", test.id_paziente.nunique())
        print("Visite test:", len(test))

    inizio = perf_counter()
    indice = IndiceNote(note)
    tempo_indice = perf_counter() - inizio

    if split:
        assert set(indice.note.id_paziente).issubset(
            set(test.id_paziente)
        )

    print("Note indicizzate:", len(indice.note))
    print("Pazienti indicizzati:", indice.note.id_paziente.nunique())
    print("Testi distinti:", indice.n_testi_unici)

    precisioni = []
    recuperi = []
    tempi = []

    aggregazioni_corrette = 0

    for concetto in sorted(VOCABOLARIO):
        inizio = perf_counter()

        risultati = indice.cerca(concetto, top_k=50)

        tempi.append(perf_counter() - inizio)

        pertinenti = risultati[
            contiene(risultati, concetto)
        ]

        precisioni.append(
            len(pertinenti) / 50
        )

        disponibili = indice.note[
            contiene(indice.note, concetto)
        ]["id_paziente"].nunique()

        massimo = min(50, disponibili)

        if massimo > 0:
            recuperi.append(
                pertinenti["id_paziente"].nunique()
                / massimo
            )

        if pertinenti["id_paziente"].nunique() < SOGLIA_PRIVACY:
            atteso = None

        else:
            associati = []

            for termine in VOCABOLARIO:
                if termine == concetto:
                    continue

                pazienti = pertinenti[
                    contiene(pertinenti, termine)
                ]["id_paziente"].nunique()

                if pazienti >= SOGLIA_PRIVACY:
                    associati.append(termine)

            atteso = {
                "concetto": concetto,
                "concetti_associati": sorted(associati)
            }

        ottenuto = recupera_evidenze(indice, concetto)

        ok = ottenuto == atteso

        aggregazioni_corrette += int(ok)

        print(
            f"{concetto}: "
            f"{'OK' if ok else 'ERRORE'}",
            flush=True
        )

    non_supportati = [
        "stipendio",
        "gruppo sanguigno",
        "automobile"
    ]

    rifiuti = sum(
        recupera_evidenze(indice, concetto) is None
        for concetto in non_supportati
    )

    totale = len(VOCABOLARIO)

    print("\n--- RISULTATI RAG ---")

    print(
        "Dataset:",
        "Sottoinsieme test" if split else "Completo"
    )

    print(f"Concetti valutati: {totale}")
    print(f"Precision@50 media: {mean(precisioni):.2%}")

    print(
        "Recupero rispetto al massimo possibile: "
        f"{mean(recuperi):.2%}"
    )

    print(
        f"Aggregazioni corrette: "
        f"{aggregazioni_corrette}/{totale}"
    )

    print(
        f"Concetti non supportati rifiutati: "
        f"{rifiuti}/{len(non_supportati)}"
    )

    print(f"Tempo indicizzazione: {tempo_indice:.2f} s")
    print(f"Tempo medio retrieval: {mean(tempi):.4f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        action="store_true",
        help="Valuta esclusivamente i pazienti di test."
    )

    args = parser.parse_args()

    main(split=args.split)
