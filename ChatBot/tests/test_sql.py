import sqlite3
from contextlib import closing

import pytest

from atlas.sql.query import (
    QueryNonConsentita,
    RisultatoSQL,
    apri_database,
    controlla_query,
    esegui_query
)
from atlas.sql.text_to_sql import genera_query
from atlas.wincare import formatta_sql


# 19 pazienti con 3 visite ciascuno: 9 donne nel 2020 (ipertese),
# 10 uomini nel 2018; un uomo senza pressione sistolica registrata.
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


def righe(sql, database):
    return esegui_query(sql, database).righe


def test_conteggio_pazienti(database):
    assert righe("SELECT COUNT(DISTINCT id_paziente) FROM visite", database) == [(19,)]


def test_filtro_temporale(database):
    sql = (
        "SELECT COUNT(DISTINCT id_paziente) FROM visite "
        "WHERE substr(data_visita, 1, 4) = '2018'"
    )
    assert righe(sql, database) == [(10,)]


def test_soglia_numerica(database):
    assert righe("SELECT COUNT(*) FROM visite WHERE pas_mmhg > 120", database) == [(54,)]


def test_gruppo_sotto_soglia(database):
    # Solo 9 pazienti ipertesi: il risultato non viene mostrato.
    assert righe("SELECT COUNT(*) FROM visite WHERE ipertensione = 1", database) == []


def test_privacy_raggruppamento(database):
    sql = "SELECT sesso, COUNT(DISTINCT id_paziente) FROM visite GROUP BY sesso"
    assert righe(sql, database) == [("M", 10)]


def test_raggruppamento_con_alias(database):
    sql = (
        "SELECT substr(data_visita, 1, 4) AS anno, COUNT(*) AS visite "
        "FROM visite GROUP BY anno"
    )
    assert righe(sql, database) == [("2018", 30)]


def test_media_ignora_valori_mancanti(database):
    assert righe("SELECT AVG(pas_mmhg) FROM visite", database) == [(130.0,)]


def test_media_con_valori_mancanti(database):
    # Nel 2018 solo 9 pazienti hanno la pressione registrata: sotto soglia.
    sql = (
        "SELECT AVG(pas_mmhg) FROM visite "
        "WHERE substr(data_visita, 1, 4) = '2018'"
    )
    assert righe(sql, database) == []


@pytest.mark.parametrize("sql", [
    "SELECT * FROM visite",
    "SELECT id_paziente FROM visite",
    "SELECT MIN(id_paziente) FROM visite",
    "SELECT sesso FROM visite",
    "SELECT sesso, pas_mmhg, COUNT(*) FROM visite GROUP BY sesso",
    "DELETE FROM visite",
    "SELECT COUNT(*) FROM visite; DROP TABLE visite",
    "SELECT COUNT(*) FROM visite WHERE id_paziente IN (SELECT id_paziente FROM visite)",
    "SELECT COUNT(*) FROM visite a JOIN visite b ON a.id_paziente = b.id_paziente",
    "SELECT COUNT(*) FROM sqlite_master",
    "SELECT COUNT(nota_clinica) FROM visite",
    "SELECT group_concat(sesso) FROM visite",
    "PRAGMA table_info(visite)",
])
def test_query_non_consentite(sql):
    with pytest.raises(QueryNonConsentita):
        controlla_query(sql)


def test_database_sola_lettura(database):
    with closing(apri_database(database)) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM visite")


class LLMFinto:
    def __init__(self, dati):
        self.dati = dati

    def genera_json(self, system, user, schema):
        return self.dati


def test_genera_query():
    dati = {"sql": "SELECT COUNT(*) FROM visite", "descrizione": "Visite"}
    assert genera_query("Quante visite?", LLMFinto(dati)).sql == dati["sql"]

    nulla = {"sql": None, "descrizione": None}
    assert genera_query("Che tempo fa?", LLMFinto(nulla)) is None

    parola = {"sql": "null", "descrizione": "null"}
    assert genera_query("Che tempo fa?", LLMFinto(parola)) is None


def test_risposta_valore_singolo():
    risultato = RisultatoSQL("", ["pazienti"], [(2069,)], [True])
    assert formatta_sql("Pazienti ipertesi", risultato) == "Pazienti ipertesi: **2069**."


def test_risposta_per_gruppi():
    risultato = RisultatoSQL("", ["sesso", "bmi"], [("F", 27.456), ("M", 28.0)], [False, True])
    testo = formatta_sql("BMI medio per sesso", risultato)
    assert "- F: **27.46**" in testo
    assert "- M: **28.00**" in testo
