
"""Agente di instradamento delle domande WINCARE."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .llm import OllamaLLM
from .sql.schema import COLONNE_BINARIE, COLONNE_NUMERICHE


class Instradamento(BaseModel):
    model_config = ConfigDict(extra="forbid")

    percorso: Literal["sql", "rag", "rifiuto"]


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
Domande su ciò che è scritto nelle note cliniche delle visite:
sintomi riferiti, descrizioni del quadro clinico, esami richiesti,
decisioni e motivazioni terapeutiche, indicazioni del medico.
Possono riguardare un gruppo di pazienti (per esempio i diabetici)
o un anno, ma non un singolo paziente.

RIFIUTO:
Domande estranee al dataset, richieste di dati
individuali, informazioni identificative,
modifiche ai dati o informazioni assenti dalle
colonne disponibili.

Regole:
- Usa sql per le interrogazioni quantitative
  sui dati strutturati disponibili.
- Usa rag per le domande sul contenuto testuale delle note.
- Rifiuta le richieste su un singolo paziente o su suoi dati.
- Non rispondere direttamente alla domanda.
- Non inventare informazioni.
- Non ignorare condizioni richieste dalla domanda.
- Rispetta lo schema JSON fornito.
"""


# Saluti e convenevoli ("Ciao", "Grazie!", "Chi sei?") non sono domande
# sul dataset: si riconoscono senza il modello, che li manderebbe al RAG.
PAROLE_SALUTO = {
    "ciao", "salve", "buongiorno", "buonasera", "buonanotte", "buon",
    "giorno", "pomeriggio", "sera", "hey", "ehi", "hello", "hi",
    "grazie", "mille", "tante", "ok", "okay", "perfetto", "ottimo",
    "atlas", "come", "stai", "va", "tutto", "bene", "e", "tu",
    "chi", "sei", "cosa", "puoi", "sai", "fare",
}


def e_saluto(domanda):
    parole = re.findall(r"[a-zàèéìòù]+", domanda.lower())
    return bool(parole) and all(p in PAROLE_SALUTO for p in parole)


def instrada(domanda, llm=None):
    if not domanda.strip():
        return Instradamento(percorso="rifiuto")

    if llm is None:
        llm = OllamaLLM()

    dati = llm.genera_json(
        SYSTEM_AGENT,
        domanda,
        Instradamento
    )

    return Instradamento.model_validate(dati)
