
import sqlite3
from contextlib import closing

import pytest
from pydantic import ValidationError

from atlas.sql.query import (
    PianoSQL,
    apri_database,
    compila_query,
    esegui_piano
)


@pytest.fixture
def database(tmp_path):
    percorso = tmp_path / "test.sqlite3"

    with closing(sqlite3.connect(percorso)) as conn:
        conn.execute("""
            CREATE TABLE visite (
                id_paziente TEXT,
                data_visita TEXT,
                sesso TEXT,
                diabete INTEGER,
                ipertensione INTEGER,
                pas_mmhg REAL
            )
        """)

        righe = []

        for i in range(19):
            gruppo_f = i < 9

            for _ in range(3):
                righe.append((
                    f"P{i}",
                    "2020-01" if gruppo_f else "2018-01",
                    "F" if gruppo_f else "M",
                    1,
                    1 if gruppo_f else 0,
                    None if i == 18 else 130.0
                ))

        conn.executemany(
            "INSERT INTO visite VALUES (?, ?, ?, ?, ?, ?)",
            righe
        )

        conn.commit()

    return percorso


def test_conteggio_pazienti(database):
    piano = PianoSQL(operazione="conta_pazienti")

    assert esegui_piano(piano, database) == 19


def test_filtro_temporale(database):
    piano = PianoSQL(
        operazione="conta_pazienti",
        anno=2018
    )

    assert esegui_piano(piano, database) == 10


def test_gruppo_sotto_soglia(database):
    piano = PianoSQL(
        operazione="conta_visite",
        filtri={"ipertensione": 1}
    )

    assert esegui_piano(piano, database) is None


def test_privacy_raggruppamento(database):
    piano = PianoSQL(
        operazione="conta_pazienti",
        raggruppa_per="sesso"
    )

    assert esegui_piano(piano, database) == [("M", 10)]


def test_media_ignora_valori_mancanti(database):
    piano = PianoSQL(
        operazione="media",
        colonna="pas_mmhg"
    )

    assert esegui_piano(piano, database) == 130.0


def test_media_con_valori_mancanti(database):
    piano = PianoSQL(
        operazione="media",
        colonna="pas_mmhg",
        anno=2018
    )

    assert esegui_piano(piano, database) is None


def test_filtro_non_autorizzato():
    with pytest.raises(ValidationError):
        PianoSQL(
            operazione="conta_pazienti",
            filtri={"id_paziente": 1}
        )


def test_colonna_non_autorizzata():
    piano = PianoSQL(
        operazione="media",
        colonna="id_paziente"
    )

    with pytest.raises(ValueError):
        compila_query(piano)


def test_database_sola_lettura(database):
    with closing(apri_database(database)) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM visite")
