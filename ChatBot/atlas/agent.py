
"""Agente di instradamento delle domande WINCARE."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from .llm import OllamaLLM
from .rag.note import VOCABOLARIO
from .sql.schema import COLONNE_BINARIE, COLONNE_NUMERICHE


class Instradamento(BaseModel):
    model_config = ConfigDict(extra="forbid")

    percorso: Literal["sql", "rag", "rifiuto"]
    concetto: str | None


SYSTEM_AGENT = f"""
Sei un agente per la consultazione del dataset WINCARE.

La tabella visite contiene una riga per visita.
Un paziente può avere più visite.

Devi scegliere uno dei seguenti percorsi.

SQL:
Domande sui dati strutturati che richiedono conteggi
di pazienti distinti, conteggi di visite o medie.

Colonne numeriche disponibili per le medie:
{", ".join(sorted(COLONNE_NUMERICHE))}

Colonne binarie disponibili per i filtri:
{", ".join(sorted(COLONNE_BINARIE))}

Sono supportati filtri per uno specifico anno,
combinazioni di filtri binari e raggruppamenti
per anno della visita o sesso.
Sono supportati anche percentuali, minimi e massimi,
soglie sui valori numerici, filtri per sesso e
intervalli di anni.

Le domande possono combinare queste operazioni.
Riconosci anche i sinonimi italiani delle colonne.

RAG:
Domande sui concetti clinici menzionati nelle note
e sui concetti che ricorrono insieme a essi.

I concetti disponibili nelle note sono:
{", ".join(sorted(VOCABOLARIO))}

RIFIUTO:
Domande estranee al dataset, richieste di dati
individuali, informazioni identificative,
modifiche ai dati o informazioni assenti dalle
colonne disponibili.

Regole:
- Usa sql per le interrogazioni quantitative
  sui dati strutturati disponibili.
- Usa rag per la ricerca di concetti nelle note.
- Per rag, specifica un solo concetto appartenente
  al vocabolario disponibile.
- Per sql e rifiuto, imposta concetto a null.
- Non rispondere direttamente alla domanda.
- Non inventare informazioni.
- Non ignorare condizioni richieste dalla domanda.
- Rispetta lo schema JSON fornito.
"""


def instrada(domanda, llm=None):
    if not domanda.strip():
        return Instradamento(
            percorso="rifiuto",
            concetto=None
        )

    if llm is None:
        llm = OllamaLLM()

    dati = llm.genera_json(
        SYSTEM_AGENT,
        domanda,
        Instradamento
    )

    scelta = Instradamento.model_validate(dati)

    if scelta.percorso == "rag":
        if scelta.concetto not in VOCABOLARIO:
            return Instradamento(
                percorso="rifiuto",
                concetto=None
            )

    elif scelta.concetto is not None:
        return Instradamento(
            percorso="rifiuto",
            concetto=None
        )

    return scelta
