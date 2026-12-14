
"""Integrazione delle pipeline SQL e RAG di WINCARE."""

import sqlite3

from chromadb.errors import ChromaError
from dataclasses import dataclass, field
from typing import Literal

from .agent import instrada
from .llm import OllamaLLM, ErroreLLM, RispostaNonValida
from .rag.indice import IndiceMancante
from .rag.risposta import Fonte, rispondi_note
from .sql.query import PianoSQL, esegui_piano
from .sql.text_to_sql import genera_piano


NON_DISPONIBILE = (
    "Non sono disponibili informazioni sufficienti "
    "per rispondere."
)


MISURE = {
    "eta_alla_visita": ("L'età media alla visita", ""),
    "pas_mmhg": ("La pressione sistolica media", "mmHg"),
    "pad_mmhg": ("La pressione diastolica media", "mmHg"),
    "fc_bpm": ("La frequenza cardiaca media", "bpm"),
    "peso_kg": ("Il peso medio", "kg"),
    "altezza_cm": ("L'altezza media", "cm"),
    "bmi": ("Il BMI medio", ""),
    "n_classi_farmaci": ("Il numero medio di classi di farmaci", ""),
    "colesterolo_tot": ("Il colesterolo totale medio", ""),
    "ldl": ("Il colesterolo LDL medio", ""),
    "hdl": ("Il colesterolo HDL medio", ""),
    "trigliceridi": ("Il valore medio dei trigliceridi", ""),
    "glicemia": ("La glicemia media", ""),
    "hba1c": ("Il valore medio dell'emoglobina glicata", ""),
    "creatinina": ("La creatinina media", ""),
    "egfr": ("Il filtrato glomerulare stimato medio", ""),
    "potassio": ("Il valore medio del potassio", ""),
    "emoglobina": ("Il valore medio dell'emoglobina", ""),
    "acido_urico": ("Il valore medio dell'acido urico", ""),
    "fe_ecocardio_pct": ("La frazione di eiezione media", "%"),
    "imt_carotideo_mm": ("Lo spessore medio intima-media carotideo", "mm")
}


CONDIZIONI = {
    "ipertensione": "è stata registrata l'ipertensione",
    "diabete": "è stato registrato il diabete",
    "dislipidemia": "è stata registrata la dislipidemia",
    "cardiopatia_ischemica": "è stata registrata la cardiopatia ischemica",
    "pregresso_infarto": "è stato registrato un pregresso infarto",
    "fibrillazione_atriale": "è stata registrata la fibrillazione atriale",
    "scompenso_cardiaco": "è stato registrato lo scompenso cardiaco",
    "insuff_renale_cronica": "è stata registrata l'insufficienza renale cronica",
    "pregresso_ictus": "è stato registrato un pregresso ictus",
    "bpco": "è stata registrata la BPCO",

    "tp_diur": "è stata registrata una terapia con diuretici",
    "tp_beta": "è stata registrata una terapia con beta-bloccanti",
    "tp_ace": "è stata registrata una terapia con ACE-inibitori",
    "tp_sart": "è stata registrata una terapia con sartani",
    "tp_ca": "è stata registrata una terapia con calcio-antagonisti",
    "tp_alfa": "è stata registrata una terapia con alfa-bloccanti",
    "tp_stat": "è stata registrata una terapia con statine",
    "tp_antiagg": "è stata registrata una terapia con antiaggreganti",
    "tp_antico": "è stata registrata una terapia con anticoagulanti",
    "tp_antiar": "è stata registrata una terapia con antiaritmici",
    "tp_orali": "è stata registrata una terapia con antidiabetici orali",
    "tp_insul": "è stata registrata una terapia con insulina",
    "tp_fibr": "è stata registrata una terapia con fibrati",

    "cambio_terapia": "è stato registrato un cambio di terapia"
}


INDICE_ASSENTE = (
    "L'indice delle note cliniche non è ancora stato costruito. "
    "Eseguire dalla cartella ChatBot: python -m atlas.rag.indice"
)


@dataclass
class RispostaWINCARE:
    percorso: Literal["sql", "rag", "rifiuto", "errore"]
    testo: str
    fonti: list[Fonte] = field(default_factory=list)


def formatta_sql(piano: PianoSQL, risultato):
    if risultato is None or risultato == []:
        return "Non posso fornire un risultato per questa richiesta."

    condizioni = [
        ("" if valore == 1 else "non ") + CONDIZIONI[nome]
        for nome, valore in piano.filtri.model_dump(
            exclude_none=True
        ).items()
    ]

    periodo = (
        f" del {piano.anno:04d}"
        if piano.anno is not None
        else ""
    )

    dettaglio = (
        " in cui " + " e ".join(condizioni)
        if condizioni
        else ""
    )

    visite = f"le visite{periodo}{dettaglio}"

    if piano.operazione == "media":
        descrizione, unita = MISURE[piano.colonna]

    else:
        descrizione = {
            "conta_pazienti": "Il numero di pazienti distinti",
            "conta_visite": "Il numero di visite"
        }[piano.operazione]

        unita = ""

    def formatta_valore(valore):
        if piano.operazione == "media":
            numero = f"{valore:,.2f}"
        else:
            numero = f"{valore:,d}"

        numero = numero.translate(
            str.maketrans(",.", ".,")
        )

        return f"{numero} {unita}" if unita else numero

    if piano.raggruppa_per is not None:
        testo = (
            f"{descrizione} per {piano.raggruppa_per}"
        )

        if periodo or dettaglio:
            testo += f", considerando {visite}"

        testo += ":\n\n"

        righe = []

        for gruppo, valore in risultato:
            if piano.raggruppa_per == "sesso":
                gruppo = {
                    "F": "Sesso femminile",
                    "M": "Sesso maschile"
                }.get(gruppo, gruppo)

            righe.append(
                f"- {gruppo}: **{formatta_valore(valore)}**"
            )

        return (
            testo
            + "\n".join(righe)
            + "\n\nSono riportati soltanto i gruppi divulgabili."
        )

    valore = formatta_valore(risultato)

    if piano.operazione == "media":
        return (
            f"{descrizione} è pari a **{valore}**, "
            f"considerando {visite}."
        )

    if piano.operazione == "conta_visite":
        return (
            f"Risultano esserci **{valore} visite**"
            f"{periodo}{dettaglio}."
        )

    if len(condizioni) == 1:
        return (
            f"Risultano esserci **{valore} pazienti** "
            f"per i quali {condizioni[0]} "
            f"in almeno una visita{periodo}."
        )

    if condizioni:
        return (
            f"Risultano esserci **{valore} pazienti** "
            f"con almeno una visita{periodo}{dettaglio}."
        )

    if piano.anno is not None:
        return (
            f"Nel {piano.anno:04d} sono stati visitati "
            f"**{valore} pazienti distinti**."
        )

    return (
        f"Risultano esserci **{valore} pazienti distinti**."
    )


class AssistenteWINCARE:

    def __init__(self, llm=None):
        self.llm = llm if llm is not None else OllamaLLM()
        self.indice = None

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

                risultato = esegui_piano(piano)

                return RispostaWINCARE(
                    "sql",
                    formatta_sql(piano, risultato)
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
                    risposta.fonti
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
