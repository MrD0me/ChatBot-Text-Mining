"""Dalle visite del CSV ai documenti del database vettoriale.

Ogni visita con una nota diventa un documento:
- testo: la nota clinica con le date ridotte al mese;
- metadati: le colonne codificate del CSV così come sono,
  usate per filtrare la ricerca e come contesto per il modello.

Le note non vengono interpretate con regole: le legge il modello
generativo al momento della risposta.
"""

import math
import re

import pandas as pd

from ..dataset import carica_csv
from ..sql.schema import COLONNE_BINARIE, COLONNE_NUMERICHE


MESI = (
    "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
    "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre"
)

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_DATA_ISO = re.compile(r"\b(\d{4})[./-](\d{1,2})[./-](\d{1,2})\b")
_DATA_NUMERICA = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4}|\d{2})\b")
_DATA_TESTUALE = re.compile(
    r"\b\d{1,2}\s+(" + "|".join(MESI) + r")\s+(\d{4})\b",
    re.IGNORECASE
)
_NUMERO_LUNGO = re.compile(r"\b\d{7,}\b")

OMESSO = "[omesso]"


def _mese_anno(mese, anno):
    mese = int(mese)

    if not 1 <= mese <= 12:
        return "[data]"

    return f"{mese:02d}/{anno}"


def maschera(testo):
    """Riduce le date al mese e toglie email e codici numerici lunghi."""
    testo = _EMAIL.sub(OMESSO, testo)
    testo = _DATA_ISO.sub(lambda m: _mese_anno(m[2], m[1]), testo)
    testo = _DATA_NUMERICA.sub(lambda m: _mese_anno(m[2], m[3]), testo)
    testo = _DATA_TESTUALE.sub(lambda m: f"{m[1]} {m[2]}", testo)
    testo = _NUMERO_LUNGO.sub(OMESSO, testo)

    return re.sub(r"\s+", " ", testo).strip()


def _valore(x):
    """Valore utilizzabile come metadato ChromaDB, oppure None se mancante."""
    if x is None:
        return None

    if isinstance(x, float) and math.isnan(x):
        return None

    if pd.isna(x):
        return None

    return x


def metadati_visita(riga):
    data = pd.to_datetime(riga["data_visita"], format="%d/%m/%Y")

    meta = {
        "id_paziente": str(riga["id_paziente"]),
        "anno": int(data.year),
        "anno_mese": data.strftime("%Y-%m"),
    }

    n_visita = _valore(riga.get("n_visita"))
    if n_visita is not None:
        meta["n_visita"] = int(n_visita)

    sesso = _valore(riga.get("sesso"))
    if sesso in ("M", "F"):
        meta["sesso"] = sesso

    for colonna in sorted(COLONNE_NUMERICHE):
        valore = _valore(riga.get(colonna))
        if valore is not None:
            meta[colonna] = float(valore)

    for colonna in sorted(COLONNE_BINARIE):
        valore = _valore(riga.get(colonna))
        if valore is not None:
            meta[colonna] = int(valore)

    return meta


def costruisci_documenti(df):
    """Una riga per visita con nota: id, testo mascherato e metadati."""
    note = df["nota_clinica"].fillna("").astype(str).str.strip()
    df = df.loc[note.ne("")].copy()

    if df["id_visita"].duplicated().any():
        raise ValueError("Identificativi di visita duplicati nel CSV.")

    documenti = pd.DataFrame({
        "id": df["id_visita"].astype(str).to_numpy(),
        "testo": df["nota_clinica"].astype(str).map(maschera).to_numpy(),
        "metadati": [
            metadati_visita(riga)
            for riga in df.to_dict("records")
        ]
    })

    return documenti[documenti["testo"].ne("")].reset_index(drop=True)


def carica_documenti():
    return costruisci_documenti(carica_csv())


# ------------------------------------------------------------------ contesto

DIAGNOSI = {
    "ipertensione": "ipertensione",
    "diabete": "diabete",
    "dislipidemia": "dislipidemia",
    "cardiopatia_ischemica": "cardiopatia ischemica",
    "pregresso_infarto": "pregresso infarto",
    "fibrillazione_atriale": "fibrillazione atriale",
    "scompenso_cardiaco": "scompenso cardiaco",
    "insuff_renale_cronica": "insufficienza renale cronica",
    "pregresso_ictus": "pregresso ictus",
    "bpco": "BPCO",
}

TERAPIE = {
    "tp_diur": "diuretici",
    "tp_beta": "beta-bloccanti",
    "tp_ace": "ACE-inibitori",
    "tp_sart": "sartani",
    "tp_ca": "calcio-antagonisti",
    "tp_alfa": "alfa-bloccanti",
    "tp_stat": "statine",
    "tp_antiagg": "antiaggreganti",
    "tp_antico": "anticoagulanti",
    "tp_antiar": "antiaritmici",
    "tp_orali": "antidiabetici orali",
    "tp_insul": "insulina",
    "tp_fibr": "fibrati",
}

MISURE = (
    ("fc_bpm", "FC", "bpm"),
    ("bmi", "BMI", ""),
    ("glicemia", "glicemia", ""),
    ("hba1c", "HbA1c", ""),
    ("colesterolo_tot", "colesterolo totale", ""),
    ("ldl", "LDL", ""),
    ("hdl", "HDL", ""),
    ("trigliceridi", "trigliceridi", ""),
    ("creatinina", "creatinina", ""),
    ("egfr", "eGFR", ""),
    ("potassio", "potassio", ""),
    ("emoglobina", "emoglobina", ""),
    ("acido_urico", "acido urico", ""),
    ("fe_ecocardio_pct", "frazione di eiezione", "%"),
    ("imt_carotideo_mm", "IMT carotideo", "mm"),
)


def _numero(x):
    testo = f"{x:.1f}".rstrip("0").rstrip(".")
    return testo.replace(".", ",")


def intestazione(meta):
    """Es. "Uomo, 71 anni · visita del 03/2019" (nessun identificativo)."""
    parti = []

    sesso = {"M": "Uomo", "F": "Donna"}.get(meta.get("sesso"))
    eta = meta.get("eta_alla_visita")

    if sesso and eta is not None:
        parti.append(f"{sesso}, {int(eta)} anni")
    elif sesso:
        parti.append(sesso)
    elif eta is not None:
        parti.append(f"{int(eta)} anni")

    anno, mese = meta["anno_mese"].split("-")
    parti.append(f"visita del {mese}/{anno}")

    return " · ".join(parti)


def dati_codificati(meta):
    """Riepilogo in italiano delle colonne codificate di una visita."""
    frasi = []

    diagnosi = [n for c, n in DIAGNOSI.items() if meta.get(c) == 1]
    if diagnosi:
        frasi.append("Diagnosi registrate: " + ", ".join(diagnosi) + ".")

    terapie = [n for c, n in TERAPIE.items() if meta.get(c) == 1]
    if terapie:
        frasi.append("Terapia registrata: " + ", ".join(terapie) + ".")

    if meta.get("cambio_terapia") == 1:
        frasi.append("Cambio di terapia registrato.")

    misure = []

    pas, pad = meta.get("pas_mmhg"), meta.get("pad_mmhg")
    if pas is not None and pad is not None:
        misure.append(f"PA {_numero(pas)}/{_numero(pad)} mmHg")

    for colonna, nome, unita in MISURE:
        if meta.get(colonna) is not None:
            misure.append(f"{nome} {_numero(meta[colonna])}{' ' + unita if unita else ''}")

    if misure:
        frasi.append("Valori: " + ", ".join(misure) + ".")

    return " ".join(frasi) if frasi else "Nessun dato codificato."
