"""RAG sulle note cliniche: piano di ricerca, recupero e risposta con citazioni.

1. Qwen3 trasforma la domanda in un piano: cosa cercare nelle note
   e quali filtri applicare alle colonne codificate.
2. L'indice recupera le note più pertinenti (una per paziente).
3. Qwen3 legge le note, numerate [1]..[k] e senza identificativi,
   e risponde citandole. Il codice controlla che ogni citazione esista.
"""

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..llm import OllamaLLM, RispostaNonValida
from ..sql.query import SOGLIA_PRIVACY
from ..sql.schema import COLONNE_BINARIE
from .config import FONTI, NUM_CTX
from .documenti import dati_codificati, intestazione


SOGLIA_NON_RAGGIUNTA = "Non posso fornire un risultato per questa richiesta."
EVIDENZE_INSUFFICIENTI = "Non sono disponibili evidenze sufficienti."
AVVERTENZA = (
    "Risposta basata su note cliniche di pazienti diversi: "
    "descrive quanto scritto dai medici e non è una valutazione clinica."
)


@dataclass
class Fonte:
    numero: int
    intestazione: str
    estratto: str


@dataclass
class RispostaNote:
    esito: Literal["risposta", "rifiuto", "soglia", "insufficiente"]
    testo: str
    fonti: list[Fonte] = field(default_factory=list)


# ------------------------------------------------------------------ piano

ColonnaBinaria = Literal[tuple(sorted(COLONNE_BINARIE))]


class FiltroGenerato(BaseModel):
    model_config = ConfigDict(extra="forbid")

    colonna: ColonnaBinaria
    valore: Literal[0, 1]


# Anno della ricerca: solo un anno esplicito ("nel 2015"); intervalli,
# confronti ed esclusioni non sono supportati e la domanda viene rifiutata.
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


class PianoNote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ricerca: str = Field(min_length=1, max_length=300)
    filtri: list[FiltroGenerato]
    sesso: Literal["M", "F"] | None


SYSTEM_PIANO = """
Prepari la ricerca nelle note cliniche del dataset WINCARE.
Ogni nota è scritta dal medico durante una visita per ipertensione.

Restituisci:
- ricerca: cosa cercare nel testo delle note (sintomi, esami,
  terapie, decisioni). I medici scrivono in linguaggio clinico:
  traduci le espressioni comuni nel termine medico e aggiungi
  dopo, tra parentesi, le parole originali della domanda.
  Non includere le condizioni sul gruppo di pazienti.
- filtri: condizioni sulle colonne codificate che la domanda
  impone al gruppo di pazienti (1 = presente, 0 = assente).
  Inserisci solo condizioni richieste esplicitamente; altrimenti [].
- sesso: "M" o "F" solo se la domanda lo richiede, altrimenti null.

Esempi:
"Come viene descritta la dispnea nei pazienti diabetici?"
→ ricerca "dispnea", filtri [{"colonna": "diabete", "valore": 1}]

"Cosa scrivono i medici quando cambiano la terapia alle donne?"
→ ricerca "modifica della terapia antipertensiva e motivazione",
  filtri [{"colonna": "cambio_terapia", "valore": 1}], sesso "F"

"Quali esami vengono richiesti ai pazienti con dolore toracico?"
→ ricerca "dolore toracico esami richiesti", filtri []

"Cosa scrivono i medici sui giramenti di testa?"
→ ricerca "vertigini (giramenti di testa)", filtri []

"Come viene annotata la stanchezza nelle donne con la pressione alta?"
→ ricerca "astenia (stanchezza)",
  filtri [{"colonna": "ipertensione", "valore": 1}], sesso "F"
"""


# Parole che devono comparire nella domanda perché un filtro sia accettato:
# il modello a volte propone filtri non richiesti, che il codice scarta.
RADICI_FILTRI = {
    "ipertensione": ("iperten", "ipertes"),
    "diabete": ("diabet",),
    "dislipidemia": ("dislipidem",),
    "cardiopatia_ischemica": ("cardiopatia ischemica", "cardiopatici ischemici"),
    "pregresso_infarto": ("infart",),
    "fibrillazione_atriale": ("fibrillazione",),
    "scompenso_cardiaco": ("scompens",),
    "insuff_renale_cronica": ("insufficienza renale", "renale cronica", "nefropat"),
    "pregresso_ictus": ("ictus",),
    "bpco": ("bpco", "broncopneumopatia"),
    "tp_diur": ("diuretic",),
    "tp_beta": ("betabloccant", "beta-bloccant", "beta bloccant"),
    "tp_ace": ("ace-inibitor", "ace inibitor", "ace-i "),
    "tp_sart": ("sartan",),
    "tp_ca": ("calcioantagonist", "calcio-antagonist", "calcio antagonist"),
    "tp_alfa": ("alfabloccant", "alfa-bloccant", "alfa bloccant", "alfalitic", "alfa-litic"),
    "tp_stat": ("statin",),
    "tp_antiagg": ("antiaggreg",),
    "tp_antico": ("anticoagul",),
    "tp_antiar": ("antiaritm",),
    "tp_orali": ("antidiabetic", "ipoglicemizzant"),
    "tp_insul": ("insulin",),
    "tp_fibr": ("fibrat",),
    "cambio_terapia": ("cambi", "modific", "variazion", "sostitu"),
}

RADICI_SESSO = {
    "F": ("donn", "femmin", "pazienti di sesso femminile"),
    "M": ("uomin", "uomo", "maschi"),
}

_NEGAZIONE = re.compile(r"\b(senza|non|assenza|esclus\w*)\b")


def filtri_fondati(domanda, generati):
    """Tiene solo i filtri nominati nella domanda e non in conflitto tra loro."""
    testo = domanda.lower()
    negata = _NEGAZIONE.search(testo) is not None
    filtri, conflitti = {}, set()

    for filtro in generati:
        colonna, valore = filtro.colonna, filtro.valore

        if not any(r in testo for r in RADICI_FILTRI.get(colonna, ())):
            continue
        if valore == 0 and not negata:
            continue
        if filtri.get(colonna, valore) != valore:
            conflitti.add(colonna)

        filtri[colonna] = valore

    return {c: v for c, v in filtri.items() if c not in conflitti}


def sesso_fondato(domanda, sesso):
    testo = domanda.lower()
    if sesso is not None and any(r in testo for r in RADICI_SESSO[sesso]):
        return sesso
    return None


def pianifica(domanda, llm):
    """Piano di ricerca, oppure None se la domanda non è supportata."""
    try:
        anno = estrai_anno(domanda)
    except ValueError:
        return None

    piano = PianoNote.model_validate(
        llm.genera_json(SYSTEM_PIANO, domanda, PianoNote)
    )

    return {
        "testo": piano.ricerca.strip(),
        "filtri": filtri_fondati(domanda, piano.filtri),
        "sesso": sesso_fondato(domanda, piano.sesso),
        "anno": anno,
    }


# ------------------------------------------------------------------ risposta

class RispostaGenerata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Prima il testo, poi il giudizio: il modello genera i campi in ordine.
    risposta: str = Field(max_length=2000)
    sufficiente: bool


SYSTEM_RISPOSTA = """
Sei ATLAS, assistente per la consultazione delle note cliniche
del dataset WINCARE. Ricevi una domanda e alcune note di visite
di pazienti diversi, numerate [1], [2], ...

Regole:
- Rispondi in italiano usando SOLO le note fornite.
- Dopo ogni affermazione cita le note da cui proviene, es. [2] o [1][3].
- Rispetta le negazioni: "nega dispnea" significa dispnea assente.
- Distingui la storia passata ("pregresso") dalla visita attuale
  e i familiari ("madre con IMA") dal paziente.
- Puoi sciogliere le sigle mediche, senza aggiungere informazioni
  che non sono nelle note.
- Non fare diagnosi, prognosi o raccomandazioni di cura.
- Non dare nomi, età precise o altri dettagli che identifichino un paziente.
- Sintetizza in poche frasi cosa emerge dalle note nel loro insieme.
- Imposta sufficiente a true se hai risposto citando le note;
  a false, con risposta vuota, solo se nessuna nota riguarda la domanda.
"""

RICHIAMO = (
    "\n\nAttenzione: la risposta precedente non citava correttamente le note. "
    "Cita ogni affermazione con il numero della nota tra parentesi quadre."
)

_CITAZIONE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def contesto(domanda, risultati):
    blocchi = [f"Domanda: {domanda}", "", "Note recuperate:"]

    for numero, r in enumerate(risultati, start=1):
        meta = r["metadati"]
        blocchi.append(
            f"[{numero}] {intestazione(meta)}. {dati_codificati(meta)}\n"
            f"Nota: {r['testo']}"
        )

    return "\n\n".join(blocchi)


def normalizza_citazioni(testo):
    """"[1, 3]" diventa "[1][3]"; restituisce testo e numeri citati."""
    citati = []

    def sostituisci(m):
        numeri = [int(n) for n in re.split(r"\s*[,;]\s*", m.group(1))]
        citati.extend(numeri)
        return "".join(f"[{n}]" for n in numeri)

    return _CITAZIONE.sub(sostituisci, testo), citati


def genera_risposta(domanda, risultati, llm):
    """Testo e numeri delle note citate, oppure None se le note non bastano."""
    messaggio = contesto(domanda, risultati)

    for tentativo in range(2):
        dati = llm.genera_json(
            SYSTEM_RISPOSTA,
            messaggio + (RICHIAMO if tentativo else ""),
            RispostaGenerata,
            num_ctx=NUM_CTX
        )
        generata = RispostaGenerata.model_validate(dati)
        testo, citati = normalizza_citazioni(generata.risposta.strip())

        # Una risposta con citazioni valide si accetta anche se il modello
        # la giudica incompleta: le fonti permettono di verificarla.
        if testo and citati and all(1 <= n <= len(risultati) for n in citati):
            return testo, sorted(set(citati))

        if not generata.sufficiente and not citati:
            return None

    raise RispostaNonValida("Citazioni assenti o non valide.")


def rispondi_note(domanda, indice, llm=None):
    if llm is None:
        llm = OllamaLLM()

    piano = pianifica(domanda, llm)

    if piano is None:
        return RispostaNote("rifiuto", "")

    ricerca = indice.cerca(
        piano["testo"],
        filtri=piano["filtri"],
        sesso=piano["sesso"],
        anno=piano["anno"],
        k=FONTI
    )

    # Gruppo filtrato con meno di 10 pazienti: nessuna nota viene mostrata.
    if ricerca.pazienti_selezionati < SOGLIA_PRIVACY:
        return RispostaNote("soglia", SOGLIA_NON_RAGGIUNTA)

    if not ricerca.risultati:
        return RispostaNote("insufficiente", EVIDENZE_INSUFFICIENTI)

    generata = genera_risposta(domanda, ricerca.risultati, llm)

    if generata is None:
        return RispostaNote("insufficiente", EVIDENZE_INSUFFICIENTI)

    testo, citati = generata

    fonti = [
        Fonte(
            numero=n,
            intestazione=intestazione(ricerca.risultati[n - 1]["metadati"]),
            estratto=ricerca.risultati[n - 1]["testo"]
        )
        for n in citati
    ]

    return RispostaNote("risposta", f"{testo}\n\n_{AVVERTENZA}_", fonti)
