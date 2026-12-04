
"""Integrazione delle pipeline SQL e RAG di WINCARE."""

import sqlite3

from dataclasses import dataclass
from typing import Literal

from .agent import instrada
from .llm import OllamaLLM, ErroreLLM, RispostaNonValida
from .note_chat import rispondi_note
from .privacy import ControlloPrivacy
from .sql import PianoSQL, esegui_piano, SOGLIA_PRIVACY
from .text_to_sql import genera_piano


NON_DISPONIBILE = (
    "Non sono disponibili informazioni sufficienti "
    "per rispondere."
)


@dataclass
class RispostaWINCARE:
    percorso: Literal["sql", "rag", "rifiuto", "errore"]
    testo: str


def formatta_sql(piano: PianoSQL, risultato):
    if risultato is None or risultato == []:
        return "Nessun risultato divulgabile per la richiesta."

    descrizione = {
        "conta_pazienti": "Pazienti distinti",
        "conta_visite": "Numero di visite",
        "media": f"Media di {piano.colonna} per visita"
    }[piano.operazione]

    def formatta_valore(valore):
        if piano.operazione == "media":
            return f"{valore:.2f}"

        return str(valore)

    if piano.raggruppa_per is not None:
        testo = descrizione + ":\n" + "\n".join(
            f"- {gruppo}: {formatta_valore(valore)}"
            for gruppo, valore in risultato
        )

    else:
        testo = (
            f"{descrizione}: "
            f"{formatta_valore(risultato)}."
        )

    filtri = [
        f"{nome} = {valore}"
        for nome, valore in piano.filtri.model_dump(
            exclude_none=True
        ).items()
    ]

    if piano.anno is not None:
        filtri.append(f"anno = {piano.anno}")

    if filtri:
        testo += (
            "\n\nFiltri applicati: "
            + ", ".join(filtri)
            + "."
        )

    return testo


class AssistenteWINCARE:

    def __init__(self, llm=None):
        self.llm = llm if llm is not None else OllamaLLM()
        self.indice = None
        self.privacy = ControlloPrivacy(SOGLIA_PRIVACY)

    def rispondi(self, domanda: str) -> RispostaWINCARE:
        try:
            scelta = instrada(domanda, self.llm)

            if scelta.percorso == "sql":
                piano = genera_piano(domanda, self.llm)

                if piano is None:
                    return RispostaWINCARE(
                        "rifiuto",
                        NON_DISPONIBILE
                    )

                risultato = esegui_piano(
                    piano,
                    controllo=self.privacy
                )

                return RispostaWINCARE(
                    "sql",
                    formatta_sql(piano, risultato)
                )

            if scelta.percorso == "rag":
                if self.indice is None:
                    from .note_index import IndiceNote

                    self.indice = IndiceNote()

                testo = rispondi_note(
                    scelta.concetto,
                    self.indice,
                    self.llm
                )

                return RispostaWINCARE("rag", testo)

            return RispostaWINCARE(
                "rifiuto",
                NON_DISPONIBILE
            )

        except (
            ErroreLLM,
            RispostaNonValida,
            ValueError,
            sqlite3.Error,
            OSError
        ):
            return RispostaWINCARE(
                "errore",
                "Impossibile elaborare la richiesta."
            )
