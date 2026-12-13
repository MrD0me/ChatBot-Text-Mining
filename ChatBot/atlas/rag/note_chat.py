
"""Generazione vincolata delle risposte RAG."""

from typing import Literal

from pydantic import ConfigDict, create_model

from ..llm import OllamaLLM
from .note_search import recupera_evidenze


SYSTEM_RAG = """
Sei un assistente per la consultazione delle note
cliniche del dataset WINCARE.

Le evidenze fornite sono aggregate.

Scegli una delle formulazioni autorizzate
dallo schema JSON.

Non aggiungere informazioni, diagnosi,
interpretazioni cliniche o dati individuali.
"""


def rispondi_note(concetto, indice, llm=None):
    evidenze = recupera_evidenze(indice, concetto)

    if evidenze is None:
        return "Non sono disponibili evidenze sufficienti."

    concetto = evidenze["concetto"]
    associati = evidenze["concetti_associati"]

    if not associati:
        return (
            f"Tra le note recuperate che menzionano "
            f"{concetto}, nessun altro concetto "
            "raggiunge la soglia minima richiesta."
        )

    termini = ", ".join(associati)

    formulazioni = (
        f"Nelle note recuperate che menzionano "
        f"{concetto} ricorrono anche: {termini}.",

        f"I concetti che ricorrono insieme a "
        f"{concetto} nelle note recuperate "
        f"sono: {termini}."
    )

    RispostaRAG = create_model(
        "RispostaRAG",
        __config__=ConfigDict(extra="forbid"),
        risposta=(Literal[formulazioni], ...)
    )

    if llm is None:
        llm = OllamaLLM()

    dati = llm.genera_json(
        SYSTEM_RAG,
        str(evidenze),
        RispostaRAG
    )

    risposta = RispostaRAG.model_validate(dati)

    return (
        risposta.risposta
        + " Si tratta di menzioni testuali, "
        "non di diagnosi confermate."
    )
