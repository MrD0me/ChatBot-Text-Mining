"""Integrazione delle pipeline SQL e RAG di WINCARE."""

import sqlite3

from dataclasses import dataclass
from typing import Literal

from .agent import instrada
from .llm import OllamaLLM, ErroreLLM, RispostaNonValida
from .rag.note_chat import rispondi_note
from .sql.query import (
    SOGLIA_PRIVACY,
    QueryNonConsentita,
    RisultatoSQL,
    esegui_query
)
from .sql.text_to_sql import genera_query


NON_DISPONIBILE = (
    "Non sono disponibili informazioni sufficienti "
    "per rispondere."
)

NON_CONSENTITA = (
    "Non posso rispondere: sono consentiti soltanto "
    "risultati aggregati sulle visite."
)

SOTTO_SOGLIA = (
    "Non posso fornire il risultato: riguarderebbe meno "
    f"di {SOGLIA_PRIVACY} pazienti."
)

@dataclass
class RispostaWINCARE:
    percorso: Literal["sql", "rag", "rifiuto", "errore"]
    testo: str
    query: str | None = None


def formatta_valore(valore):
    """Le medie arrivano con molti decimali (136.19412...): si arrotondano a 2."""
    if isinstance(valore, float):
        return f"{valore:.2f}"

    return str(valore)


def _intestazione(colonna):
    return colonna.replace("_", " ")


def formatta_sql(descrizione, risultato: RisultatoSQL):
    """Testo della risposta: i numeri vengono sempre dal database."""
    righe, colonne = risultato.righe, risultato.colonne

    if not righe:
        return SOTTO_SOGLIA

    titolo = descrizione or "Risultato"

    # Un solo valore: una frase.
    if len(righe) == 1 and len(colonne) == 1:
        return f"{titolo}: **{formatta_valore(righe[0][0])}**."

    # Le colonne non aggregate sono le etichette dei gruppi, le altre i valori.
    etichette = [i for i, a in enumerate(risultato.aggregate) if not a]
    misure = [i for i, a in enumerate(risultato.aggregate) if a]

    elenco = []

    for riga in righe:
        nome = " · ".join(formatta_valore(riga[i]) for i in etichette)
        valori = [(colonne[i], formatta_valore(riga[i])) for i in misure]

        if len(valori) == 1:
            dettaglio = f"**{valori[0][1]}**"
        else:
            dettaglio = " · ".join(
                f"{_intestazione(c)} **{v}**" for c, v in valori
            )

        elenco.append(f"- {nome}: {dettaglio}" if nome else f"- {dettaglio}")

    testo = f"{titolo}:\n\n" + "\n".join(elenco)

    if etichette:
        testo += (
            f"\n\nSono riportati soltanto i gruppi con almeno "
            f"{SOGLIA_PRIVACY} pazienti."
        )

    return testo


class AssistenteWINCARE:

    def __init__(self, llm=None):
        self.llm = llm if llm is not None else OllamaLLM()
        self.indice = None

    def rispondi(self, domanda: str) -> RispostaWINCARE:
        try:
            scelta = instrada(domanda, self.llm)

            if scelta.percorso == "sql":
                generata = genera_query(domanda, self.llm)

                if generata is None:
                    return RispostaWINCARE(
                        "rifiuto",
                        NON_DISPONIBILE
                    )

                try:
                    risultato = esegui_query(generata.sql)
                except QueryNonConsentita:
                    return RispostaWINCARE(
                        "rifiuto",
                        NON_CONSENTITA,
                        generata.sql
                    )

                return RispostaWINCARE(
                    "sql",
                    formatta_sql(generata.descrizione, risultato),
                    risultato.query
                )

            if scelta.percorso == "rag":
                if self.indice is None:
                    from .rag.note_index import IndiceNote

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
