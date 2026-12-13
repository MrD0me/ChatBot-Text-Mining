
"""Accesso in sola lettura e interrogazioni aggregate."""

import sqlite3
from pathlib import Path
from contextlib import closing
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..dataset import PERCORSO_DB


SOGLIA_PRIVACY = 10

COLONNE_MEDIE = {
    "eta_alla_visita", "pas_mmhg", "pad_mmhg", "fc_bpm",
    "peso_kg", "altezza_cm", "bmi", "n_classi_farmaci",
    "colesterolo_tot", "ldl", "hdl", "trigliceridi",
    "glicemia", "hba1c", "creatinina", "egfr", "potassio",
    "emoglobina", "acido_urico", "fe_ecocardio_pct",
    "imt_carotideo_mm"
}


class FiltriSQL(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ipertensione: Literal[0, 1] | None = None
    diabete: Literal[0, 1] | None = None
    dislipidemia: Literal[0, 1] | None = None
    cardiopatia_ischemica: Literal[0, 1] | None = None
    pregresso_infarto: Literal[0, 1] | None = None
    fibrillazione_atriale: Literal[0, 1] | None = None
    scompenso_cardiaco: Literal[0, 1] | None = None
    insuff_renale_cronica: Literal[0, 1] | None = None
    pregresso_ictus: Literal[0, 1] | None = None
    bpco: Literal[0, 1] | None = None

    tp_diur: Literal[0, 1] | None = None
    tp_beta: Literal[0, 1] | None = None
    tp_ace: Literal[0, 1] | None = None
    tp_sart: Literal[0, 1] | None = None
    tp_ca: Literal[0, 1] | None = None
    tp_alfa: Literal[0, 1] | None = None
    tp_stat: Literal[0, 1] | None = None
    tp_antiagg: Literal[0, 1] | None = None
    tp_antico: Literal[0, 1] | None = None
    tp_antiar: Literal[0, 1] | None = None
    tp_orali: Literal[0, 1] | None = None
    tp_insul: Literal[0, 1] | None = None
    tp_fibr: Literal[0, 1] | None = None

    cambio_terapia: Literal[0, 1] | None = None


COLONNE_BINARIE = set(FiltriSQL.model_fields)


class PianoSQL(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operazione: Literal[
        "conta_pazienti", "conta_visite", "media"
    ]

    colonna: str | None = None

    filtri: FiltriSQL = Field(default_factory=FiltriSQL)

    anno: int | None = Field(
        default=None, ge=1, le=9999
    )

    raggruppa_per: Literal["anno", "sesso"] | None = None


def apri_database(percorso=PERCORSO_DB):
    uri = Path(percorso).resolve().as_uri() + "?mode=ro"

    conn = sqlite3.connect(uri, uri=True)
    conn.execute("PRAGMA query_only = ON")

    return conn


def leggi_schema(percorso=PERCORSO_DB):
    with closing(apri_database(percorso)) as conn:
        return {
            riga[1]: riga[2]
            for riga in conn.execute(
                "PRAGMA table_info(visite)"
            )
        }


def _parti_query(piano):
    condizioni = []
    parametri = []

    for colonna, valore in piano.filtri.model_dump(
        exclude_none=True
    ).items():

        if colonna not in COLONNE_BINARIE:
            raise ValueError("Filtro non autorizzato.")

        condizioni.append(f'"{colonna}" = ?')
        parametri.append(valore)

    if piano.anno is not None:
        condizioni.append("substr(data_visita, 1, 4) = ?")
        parametri.append(f"{piano.anno:04d}")

    if piano.operazione == "media":
        if piano.colonna not in COLONNE_MEDIE:
            raise ValueError(
                "Colonna non autorizzata per la media."
            )

        aggregato = f'AVG("{piano.colonna}")'

        condizioni.append(
            f'"{piano.colonna}" IS NOT NULL'
        )

    else:
        if piano.colonna is not None:
            raise ValueError(
                "Il conteggio non richiede una colonna."
            )

        aggregato = {
            "conta_pazienti": "COUNT(DISTINCT id_paziente)",
            "conta_visite": "COUNT(*)"
        }[piano.operazione]

    gruppo = {
        "anno": "substr(data_visita, 1, 4)",
        "sesso": "sesso"
    }.get(piano.raggruppa_per)

    if gruppo:
        condizioni.append(f"{gruppo} IS NOT NULL")

    where = (
        " WHERE " + " AND ".join(condizioni)
        if condizioni else ""
    )

    return aggregato, gruppo, where, parametri


def compila_query(piano):
    aggregato, gruppo, where, parametri = _parti_query(piano)

    if gruppo:
        select = f"{gruppo} AS gruppo, {aggregato} AS valore"
    else:
        select = f"{aggregato} AS valore"

    query = f"SELECT {select} FROM visite{where}"

    if gruppo:
        query += f" GROUP BY {gruppo}"

    query += " HAVING COUNT(DISTINCT id_paziente) >= ?"

    if gruppo:
        query += " ORDER BY gruppo"

    return query, parametri + [SOGLIA_PRIVACY]


def _coorti(conn, piano, righe):
    _, gruppo, where, parametri = _parti_query(piano)

    if gruppo:
        coorti = {
            riga[0]: set()
            for riga in righe
        }

        query = (
            f"SELECT rowid, id_paziente, {gruppo} "
            f"FROM visite{where}"
        )

        for visita, paziente, valore in conn.execute(
            query, parametri
        ):
            if valore in coorti:
                coorti[valore].add((visita, paziente))

        return list(coorti.values())

    query = (
        f"SELECT rowid, id_paziente FROM visite{where}"
    )

    return [set(conn.execute(query, parametri))]


def esegui_piano(
    piano,
    percorso=PERCORSO_DB,
    *,
    controllo=None
):
    query, parametri = compila_query(piano)

    with closing(apri_database(percorso)) as conn:
        conn.execute("BEGIN")

        righe = conn.execute(
            query, parametri
        ).fetchall()

        if righe and controllo is not None:
            coorti = _coorti(conn, piano, righe)

            if not controllo.verifica_e_registra(coorti):
                return None

    if piano.raggruppa_per is not None:
        return righe

    return righe[0][0] if righe else None
