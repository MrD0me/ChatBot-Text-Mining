
"""Caricamento e preparazione del dataset WINCARE."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd


CARTELLA_DATA = Path(__file__).resolve().parent.parent / "data"

PERCORSO_CSV = CARTELLA_DATA / "wincare_visite_anonym.csv"
PERCORSO_DB = CARTELLA_DATA / "wincare.sqlite3"


def carica_csv(percorso=PERCORSO_CSV):
    return pd.read_csv(
        percorso,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        dtype={
            "id_paziente": str,
            "id_visita": str
        },
        low_memory=False
    )


def prepara_visite(df):
    df = df.drop(columns=[
        "nota_clinica",
        "residenza_comune",
        "residenza_provincia",
        "provenienza",
        "anno_nascita",
        "giorni_da_prima_visita"
    ])

    df["data_visita"] = pd.to_datetime(
        df["data_visita"],
        format="%d/%m/%Y",
        errors="raise"
    ).dt.strftime("%Y-%m")

    return df


def crea_database(
    percorso_csv=PERCORSO_CSV,
    percorso_db=PERCORSO_DB
):
    df = prepara_visite(carica_csv(percorso_csv))

    with closing(sqlite3.connect(percorso_db)) as conn:
        df.to_sql(
            "visite",
            conn,
            if_exists="replace",
            index=False
        )

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_visite_paziente
            ON visite(id_paziente)
        """)

        conn.commit()

    return percorso_db