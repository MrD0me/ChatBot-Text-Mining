
"""Caricamento e preparazione delle note cliniche WINCARE."""

import re

from ..dataset import carica_csv


PATTERN_DATE = re.compile(
    r"\b(?:"
    r"\d{1,2}[./-]\d{1,2}[./-](?:\d{4}|\d{2})"
    r"|"
    r"\d{4}[./-]\d{1,2}[./-]\d{1,2}"
    r")\b"
)


VOCABOLARIO = (
    "ipertensione", "diabete", "dislipidemia",
    "dispnea", "dolore toracico", "edemi", "cefalea",
    "fibrillazione atriale", "scompenso cardiaco",
    "ecocardiogramma", "ecg", "creatinina", "glicemia",
    "esami ematochimici", "attività fisica", "dieta",
    "fumo", "follow-up", "asintomatico", "asintomatica",
    "ipotensione", "terapia", "controllo"
)


PATTERN_CLINICO = re.compile(
    r"\b(?:" + "|".join(map(re.escape, VOCABOLARIO)) + r")\b",
    re.IGNORECASE
)


def carica_note():
    df = carica_csv()

    note = df.loc[
        df["nota_clinica"].notna(),
        ["id_paziente", "nota_clinica"]
    ].copy()

    note["nota_clinica"] = (
        note["nota_clinica"].str.strip()
    )

    note = note[note["nota_clinica"].ne("")]

    return note.reset_index(drop=True)


def statistiche_note(note):
    lunghezze = note["nota_clinica"].str.len()

    return {
        "note": len(note),
        "pazienti": note["id_paziente"].nunique(),
        "lunghezza_media": round(float(lunghezze.mean()), 2),
        "lunghezza_massima": int(lunghezze.max()),
        "note_con_possibili_date": int(
            note["nota_clinica"].str.contains(
                PATTERN_DATE
            ).sum()
        )
    }


def testo_controllato(testo):
    termini = [
        match.group().lower()
        for match in PATTERN_CLINICO.finditer(testo)
    ]

    return " ".join(dict.fromkeys(termini))


def prepara_note(note):
    risultato = note[["id_paziente"]].copy()

    risultato["testo_indice"] = (
        note["nota_clinica"].map(testo_controllato)
    )

    risultato = risultato[
        risultato["testo_indice"].ne("")
    ]

    return risultato.reset_index(drop=True)
