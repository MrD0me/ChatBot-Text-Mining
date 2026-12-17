"""Integrazione delle pipeline SQL e RAG di WINCARE."""

import sqlite3

from chromadb.errors import ChromaError
from dataclasses import dataclass, field
from typing import Literal

from .agent import e_saluto, instrada
from .llm import OllamaLLM, ErroreLLM, RispostaNonValida
from .rag.indice import IndiceMancante
from .rag.risposta import Fonte, rispondi_note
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

PRESENTAZIONE = (
    "Ciao, sono ATLAS. Rispondo a domande sul dataset WINCARE: "
    "conteggi, medie e percentuali sulle visite (per esempio "
    "\"Quanti pazienti sono ipertesi?\") oppure su ciò che i medici "
    "scrivono nelle note cliniche (per esempio \"Come viene descritta "
    "la dispnea nei pazienti diabetici?\")."
)

INDICE_ASSENTE = (
    "L'indice delle note cliniche non è ancora stato costruito. "
    "Eseguire dalla cartella ChatBot: python -m atlas.rag.indice"
)


@dataclass
class RispostaWINCARE:
    percorso: Literal["sql", "rag", "saluto", "rifiuto", "errore"]
    testo: str
    query: str | None = None
    fonti: list[Fonte] = field(default_factory=list)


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
        if e_saluto(domanda):
            return RispostaWINCARE("saluto", PRESENTAZIONE)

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
                        query=generata.sql
                    )

                return RispostaWINCARE(
                    "sql",
                    formatta_sql(generata.descrizione, risultato),
                    query=risultato.query
                )

            if scelta.percorso == "rag":
                if self.indice is None:
                    from .rag.indice import IndiceNote

                    self.indice = IndiceNote()

                risposta = rispondi_note(
                    domanda,
                    self.indice,
                    self.llm
                )

                if risposta.esito == "rifiuto":
                    return RispostaWINCARE(
                        "rifiuto",
                        NON_DISPONIBILE
                    )

                return RispostaWINCARE(
                    "rag",
                    risposta.testo,
                    fonti=risposta.fonti
                )

            return RispostaWINCARE(
                "rifiuto",
                NON_DISPONIBILE
            )

        except IndiceMancante:
            return RispostaWINCARE("errore", INDICE_ASSENTE)

        except (
            ErroreLLM,
            RispostaNonValida,
            ValueError,
            sqlite3.Error,
            ChromaError,
            OSError
        ):
            return RispostaWINCARE(
                "errore",
                "Impossibile elaborare la richiesta."
            )
