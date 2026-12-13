
"""Traduzione delle domande in piani SQL strutturati."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..llm import OllamaLLM
from .query import (
    PianoSQL,
    COLONNE_BINARIE,
    COLONNE_MEDIE
)


ColonnaBinaria = Literal[tuple(sorted(COLONNE_BINARIE))]
ColonnaNumerica = Literal[tuple(sorted(COLONNE_MEDIE))]


class FiltroGenerato(BaseModel):
    model_config = ConfigDict(extra="forbid")

    colonna: ColonnaBinaria
    valore: Literal[0, 1]


class PianoGenerato(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operazione: Literal[
        "conta_pazienti", "conta_visite", "media"
    ]

    colonna: ColonnaNumerica | None
    filtri: list[FiltroGenerato]
    anno: int | None = Field(ge=1, le=9999)
    raggruppa_per: Literal["anno", "sesso"] | None


class RispostaSQL(BaseModel):
    model_config = ConfigDict(extra="forbid")

    piano: PianoGenerato | None


SYSTEM_SQL = f"""
Sei un assistente che interpreta domande in italiano
sul dataset clinico WINCARE.

La tabella visite contiene una riga per visita.
Un paziente può avere più visite.

Operazioni disponibili:
- conta_pazienti: conta i pazienti distinti.
- conta_visite: conta le visite.
- media: calcola la media dei valori disponibili
  nelle visite selezionate.

Colonne utilizzabili come filtri binari:
{", ".join(sorted(COLONNE_BINARIE))}

Il campo filtri è una lista di condizioni esplicite.

Regole fondamentali per i filtri:
- Inserisci soltanto le condizioni richieste dalla domanda.
- Usa 1 quando la condizione è richiesta come presente.
- Usa 0 quando la condizione è richiesta come assente.
- Non usare 0 per le condizioni non menzionate.
- Se non sono richieste condizioni binarie, usa [].
- Non aggiungere filtri per completare lo schema.
- Non inserire più volte la stessa colonna.
- Più filtri sono combinati con AND.

Esempi di interpretazione dei filtri:

"Visite con BPCO":
[{{"colonna": "bpco", "valore": 1}}]

"Visite con BPCO ma senza pregresso ictus":
[
    {{"colonna": "bpco", "valore": 1}},
    {{"colonna": "pregresso_ictus", "valore": 0}}
]

"Peso medio delle visite":
[]

Il campo anno seleziona le visite di uno specifico anno.
Non riguarda l'anno di nascita o di diagnosi.
Se non è richiesto un anno, usa null.

Il campo raggruppa_per può contenere:
- anno: raggruppamento per anno della visita.
- sesso: raggruppamento per sesso registrato.
- null: nessun raggruppamento.

Colonne utilizzabili per calcolare una media:
{", ".join(sorted(COLONNE_MEDIE))}

Per i conteggi, imposta colonna a null.
Per le medie, specifica la colonna richiesta.

Non omettere condizioni richieste dalla domanda.
Non aggiungere condizioni non richieste.
Non inventare colonne o informazioni.
Non calcolare direttamente il risultato.
Non identificare singoli pazienti.

Se la domanda non è risolvibile con le operazioni
disponibili, oppure richiede informazioni assenti
o non autorizzate, restituisci un piano null.

Rispetta lo schema JSON fornito.
"""


def estrai_anno(domanda: str) -> int | None:
    anni = re.findall(r"\b[1-9]\d{3}\b", domanda)

    if not anni:
        return None

    if len(anni) != 1:
        raise ValueError("Intervalli temporali non supportati.")

    prefisso = r"(?:nel|nell['’]anno|durante il|per l['’]anno)"

    match = re.search(
        rf"\b{prefisso}\s+([1-9]\d{{3}})\s*[?!.]*\s*$",
        domanda,
        re.IGNORECASE
    )

    if match is None:
        match = re.match(
            rf"\s*{prefisso}\s+([1-9]\d{{3}})\s*,\s*\S",
            domanda,
            re.IGNORECASE
        )

    esclusioni = re.search(
        r"\b(?:non\s+nel|non\s+nell['’]anno|non\s+durante|"
        r"non\s+per|prima|dopo|fino|tranne|eccetto|"
        r"escludendo|confront\w*|rispetto|dal)\b",
        domanda,
        re.IGNORECASE
    )

    if match is None or esclusioni:
        raise ValueError("Condizione temporale non supportata.")

    return int(match.group(1))


def genera_piano(domanda: str, llm=None) -> PianoSQL | None:
    try:
        anno = estrai_anno(domanda)
    except ValueError:
        return None

    if llm is None:
        llm = OllamaLLM()

    dati = llm.genera_json(
        SYSTEM_SQL,
        domanda,
        RispostaSQL
    )

    piano = RispostaSQL.model_validate(dati).piano

    if piano is None:
        return None

    if piano.anno is not None and piano.anno != anno:
        return None

    filtri = {}

    for filtro in piano.filtri:
        if filtro.colonna in filtri:
            raise ValueError("Filtro duplicato.")

        filtri[filtro.colonna] = filtro.valore

    colonna = (
        piano.colonna
        if piano.operazione == "media"
        else None
    )

    return PianoSQL(
        operazione=piano.operazione,
        colonna=colonna,
        filtri=filtri,
        anno=anno,
        raggruppa_per=piano.raggruppa_per
    )
