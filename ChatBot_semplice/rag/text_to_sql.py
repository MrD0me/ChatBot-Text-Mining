
"""Traduzione delle domande in piani SQL strutturati."""

import re

from pydantic import BaseModel, ConfigDict

from .llm import OllamaLLM
from .sql import (
    PianoSQL,
    COLONNE_BINARIE,
    COLONNE_MEDIE
)


class RispostaSQL(BaseModel):
    model_config = ConfigDict(extra="forbid")

    piano: PianoSQL | None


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

Valori dei filtri:
- 1: condizione o terapia registrata come presente.
- 0: condizione o terapia registrata come assente.
- null: filtro non applicato.

Più filtri sono combinati con AND.

Il campo anno seleziona le visite di uno specifico anno.
Non riguarda l'anno di nascita o di diagnosi.
Non inserire mai l'anno nei filtri binari.

Il campo raggruppa_per può contenere:
- anno: raggruppamento per anno della visita.
- sesso: raggruppamento per sesso registrato.
- null: nessun raggruppamento.

Colonne utilizzabili per calcolare una media:
{", ".join(sorted(COLONNE_MEDIE))}

Per i conteggi, imposta colonna a null.
Per le medie, specifica la colonna richiesta.
Se non servono filtri binari, usa un oggetto vuoto.
Se non viene richiesto un anno, usa anno null.

Non omettere le condizioni richieste dalla domanda.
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

    match = re.search(
        r"\b(?:nel|nell['’]anno|durante il|per l['’]anno)"
        r"\s+([1-9]\d{3})\s*[?!.]*\s*$",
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

    if anno is not None:
        piano = PianoSQL.model_validate({
            **piano.model_dump(),
            "anno": anno
        })

    return piano
