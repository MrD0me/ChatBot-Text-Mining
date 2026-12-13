
import sqlite3
from contextlib import closing

import pytest

from atlas.sql.privacy import ControlloPrivacy
from atlas.sql.query import PianoSQL, esegui_piano


@pytest.fixture
def database(tmp_path):
    percorso = tmp_path / "test.sqlite3"

    with closing(sqlite3.connect(percorso)) as conn:
        conn.execute("""
            CREATE TABLE visite (
                id_paziente TEXT,
                sesso TEXT,
                diabete INTEGER,
                pas_mmhg REAL
            )
        """)

        righe = [
            (
                f"P{i}",
                "F" if i < 7 else "M",
                int(i >= 7),
                None if i < 7 else 130.0
            )
            for i in range(100)
        ]

        conn.executemany(
            "INSERT INTO visite VALUES (?, ?, ?, ?)",
            righe
        )

        conn.commit()

    return percorso


def test_blocca_conteggio_successivo(database):
    controllo = ControlloPrivacy()

    totale = PianoSQL(operazione="conta_pazienti")

    filtrato = PianoSQL(
        operazione="conta_pazienti",
        filtri={"diabete": 1}
    )

    assert esegui_piano(
        totale, database, controllo=controllo
    ) == 100

    assert esegui_piano(
        filtrato, database, controllo=controllo
    ) is None

    assert esegui_piano(
        totale, database, controllo=controllo
    ) == 100


def test_blocca_raggruppamento_successivo(database):
    controllo = ControlloPrivacy()

    totale = PianoSQL(operazione="conta_pazienti")

    gruppi = PianoSQL(
        operazione="conta_pazienti",
        raggruppa_per="sesso"
    )

    assert esegui_piano(
        gruppi, database
    ) == [("M", 93)]

    assert esegui_piano(
        totale, database, controllo=controllo
    ) == 100

    assert esegui_piano(
        gruppi, database, controllo=controllo
    ) is None


def test_media_usa_solo_valori_presenti(database):
    controllo = ControlloPrivacy()

    totale = PianoSQL(operazione="conta_pazienti")

    media = PianoSQL(
        operazione="media",
        colonna="pas_mmhg"
    )

    assert esegui_piano(media, database) == 130.0

    assert esegui_piano(
        totale, database, controllo=controllo
    ) == 100

    assert esegui_piano(
        media, database, controllo=controllo
    ) is None
