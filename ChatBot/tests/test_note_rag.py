
from unittest.mock import Mock

import pandas as pd

from atlas.rag.note import prepara_note
from atlas.rag.note import testo_controllato as estrai_testo
from atlas.rag.note_search import recupera_evidenze


def crea_indice(righe):
    indice = Mock()

    indice.cerca.return_value = pd.DataFrame(
        righe,
        columns=["id_paziente", "testo_indice"]
    )

    return indice


def test_testo_controllato():
    testo = "Mario Rossi, Napoli, 12/05/2020. Dispnea ed ECG."

    assert estrai_testo(testo) == "dispnea ecg"


def test_preparazione_note():
    note = pd.DataFrame({
        "id_paziente": ["P1", "P2"],
        "nota_clinica": ["Controllo ECG", "Testo generico"]
    })

    risultato = prepara_note(note)

    assert len(risultato) == 1
    assert risultato.iloc[0]["testo_indice"] == "controllo ecg"
    assert "nota_clinica" not in risultato.columns


def test_aggregazione_evidenze():
    indice = crea_indice([
        (f"P{i}", "dispnea terapia")
        for i in range(10)
    ])

    assert recupera_evidenze(indice, "dispnea") == {
        "concetto": "dispnea",
        "concetti_associati": ["terapia"]
    }


def test_soglia_pazienti_distinti():
    indice = crea_indice([
        (f"P{i}", "dispnea terapia")
        for i in range(9)
        for _ in range(3)
    ])

    assert recupera_evidenze(indice, "dispnea") is None


def test_concetto_associato_sotto_soglia():
    indice = crea_indice([
        (f"P{i}", "dispnea terapia" if i < 9 else "dispnea")
        for i in range(10)
    ])

    assert recupera_evidenze(indice, "dispnea") == {
        "concetto": "dispnea",
        "concetti_associati": []
    }


def test_esclusione_note_non_pertinenti():
    indice = crea_indice(
        [(f"P{i}", "dispnea") for i in range(9)]
        + [("P10", "terapia ecg")]
    )

    assert recupera_evidenze(indice, "dispnea") is None


def test_concetto_non_supportato():
    indice = Mock()

    assert recupera_evidenze(indice, "stipendio") is None

    indice.cerca.assert_not_called()
