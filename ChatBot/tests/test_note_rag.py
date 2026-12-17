"""Test del RAG sulle note con dati sintetici (nessun dato reale, nessun Ollama, nessun BGE-M3)."""

import hashlib
import re

import numpy as np
import pandas as pd
import pytest

from atlas.agent import e_saluto
from atlas.llm import RispostaNonValida
from atlas.rag.documenti import (
    costruisci_documenti,
    dati_codificati,
    intestazione,
    maschera,
)
from atlas.rag.indice import IndiceMancante, IndiceNote, costruisci_indice
from atlas.rag.risposta import (
    EVIDENZE_INSUFFICIENTI,
    SOGLIA_NON_RAGGIUNTA,
    FiltroGenerato,
    filtri_fondati,
    normalizza_citazioni,
    rispondi_note,
    sesso_fondato,
)
from atlas.rag.sigle import espandi
from atlas.wincare import AssistenteWINCARE


# ------------------------------------------------------------------ simulatori

class ModelloFinto:
    """Embedding deterministici "bag of words" al posto di BGE-M3."""

    def encode(self, testi, **_):
        vettori = np.zeros((len(testi), 64), dtype=np.float32)

        for i, testo in enumerate(testi):
            for parola in re.findall(r"\w+", testo.lower()):
                h = int(hashlib.md5(parola.encode()).hexdigest(), 16)
                vettori[i, h % 64] += 1

        norme = np.linalg.norm(vettori, axis=1, keepdims=True)
        return vettori / np.where(norme == 0, 1, norme)


class LLMFinto:
    """Restituisce in ordine le risposte JSON preparate, per schema."""

    def __init__(self, **risposte):
        self.risposte = {k: list(v) for k, v in risposte.items()}
        self.chiamate = []

    def genera_json(self, system, user, schema, **opzioni):
        self.chiamate.append((schema.__name__, user, opzioni))
        return self.risposte[schema.__name__].pop(0)


def riga(id_visita, paziente, nota, diabete=0, sesso="M", data="15/03/2019"):
    return {
        "id_visita": id_visita, "id_paziente": paziente, "n_visita": 1,
        "data_visita": data, "giorni_da_prima_visita": 0, "sesso": sesso,
        "anno_nascita": 1950, "eta_alla_visita": 69, "residenza_comune": "X",
        "pas_mmhg": 150.0, "pad_mmhg": 90.0, "diabete": diabete, "tp_ca": 1,
        "cambio_terapia": np.nan, "nota_clinica": nota,
    }


def dataset_sintetico():
    righe = []
    for i in range(12):
        righe.append(riga(f"V{i}a", f"P{i}", f"Riferisce dispnea da sforzo moderato {i}.", diabete=1))
        righe.append(riga(f"V{i}b", f"P{i}", f"Controllo pressorio buono, nega dispnea {i}.", diabete=1))
    for i in range(12, 24):
        righe.append(riga(f"V{i}", f"P{i}", f"Cefalea serale, si aggiunge amlodipina {i}.", sesso="F"))
    righe.append(riga("V99", "P99", "   "))
    return pd.DataFrame(righe)


@pytest.fixture
def indice(tmp_path):
    documenti = costruisci_documenti(dataset_sintetico())
    costruisci_indice(documenti, percorso=tmp_path, modello=ModelloFinto())
    return IndiceNote(tmp_path, modello=ModelloFinto())


# ------------------------------------------------------------------ documenti

def test_maschera_date_e_codici():
    testo = (
        "Visita del 12/03/2019, ECG il 2020-01-05 e il 3 marzo 2021. "
        "PA 150/90. Tel 0811234567, mail a.b@esempio.it"
    )

    assert maschera(testo) == (
        "Visita del 03/2019, ECG il 01/2020 e il marzo 2021. "
        "PA 150/90. Tel [omesso], mail [omesso]"
    )


def test_data_non_valida_rimossa():
    assert maschera("controllo 05/13/2019") == "controllo [data]"


def test_documenti_e_metadati():
    documenti = costruisci_documenti(dataset_sintetico())

    assert len(documenti) == 36  # la nota vuota è esclusa
    meta = documenti.iloc[0]["metadati"]

    assert meta["id_paziente"] == "P0"
    assert meta["anno"] == 2019 and meta["anno_mese"] == "2019-03"
    assert meta["diabete"] == 1 and meta["tp_ca"] == 1
    assert "cambio_terapia" not in meta  # valore mancante: niente metadato
    assert "residenza_comune" not in meta and "anno_nascita" not in meta


def test_visite_duplicate():
    df = dataset_sintetico()
    df.loc[1, "id_visita"] = df.loc[0, "id_visita"]

    with pytest.raises(ValueError):
        costruisci_documenti(df)


def test_intestazione_e_dati_codificati():
    meta = {"sesso": "F", "eta_alla_visita": 71.0, "anno_mese": "2019-03",
            "diabete": 1, "tp_ca": 1, "pas_mmhg": 145.0, "pad_mmhg": 85.0}

    assert intestazione(meta) == "Donna, 71 anni · visita del 03/2019"
    assert dati_codificati(meta) == (
        "Diagnosi registrate: diabete. Terapia registrata: calcio-antagonisti. "
        "Valori: PA 145/85 mmHg."
    )


def test_espansione_sigle():
    assert espandi("pazienti con DM2") == "pazienti con DM2 (diabete mellito tipo 2)"
    assert "DM2" in espandi("dispnea nei diabetici")
    assert espandi("cefalea") == "cefalea"


# ------------------------------------------------------------------ indice

def test_indice_mancante(tmp_path):
    with pytest.raises(IndiceMancante):
        IndiceNote(tmp_path, modello=ModelloFinto())


def test_ricerca_una_nota_per_paziente(indice):
    ricerca = indice.cerca("dispnea da sforzo", k=8)
    pazienti = [r["metadati"]["id_paziente"] for r in ricerca.risultati]

    assert len(indice) == 36
    assert ricerca.pazienti_selezionati == 24
    assert len(pazienti) == 8 and len(set(pazienti)) == 8
    assert "dispnea" in ricerca.risultati[0]["testo"]


def test_ricerca_con_filtri(indice):
    ricerca = indice.cerca("dispnea", filtri={"diabete": 1}, k=20)

    assert ricerca.pazienti_selezionati == 12
    assert all(r["metadati"]["diabete"] == 1 for r in ricerca.risultati)

    donne = indice.cerca("cefalea", sesso="F", k=20)
    assert all(r["metadati"]["sesso"] == "F" for r in donne.risultati)


def test_soglia_pazienti(indice):
    # Nessuna visita del 2018: gruppo vuoto, nessuna nota recuperata.
    ricerca = indice.cerca("dispnea", anno=2018)

    assert ricerca.pazienti_selezionati == 0
    assert ricerca.risultati == []


def test_formato_filtri_chroma():
    assert IndiceNote.where() is None
    assert IndiceNote.where({"diabete": 1}) == {"diabete": 1}
    assert IndiceNote.where({"diabete": 1}, sesso="F", anno=2019) == {
        "$and": [{"diabete": 1}, {"sesso": "F"}, {"anno": 2019}]
    }


# ------------------------------------------------------------------ risposta

PIANO_DISPNEA = {"ricerca": "dispnea", "filtri": [{"colonna": "diabete", "valore": 1}], "sesso": None}


def filtri(*coppie):
    return [FiltroGenerato(colonna=c, valore=v) for c, v in coppie]


def test_filtri_non_richiesti_scartati():
    domanda = "Quali esami vengono richiesti ai pazienti con dolore toracico?"

    assert filtri_fondati(domanda, filtri(("dislipidemia", 0), ("dislipidemia", 1))) == {}


def test_filtri_richiesti_mantenuti():
    domanda = "Cosa scrivono i medici sui diabetici senza insulina?"

    assert filtri_fondati(
        domanda, filtri(("diabete", 1), ("tp_insul", 0), ("bpco", 1))
    ) == {"diabete": 1, "tp_insul": 0}


def test_filtro_assente_richiede_negazione():
    assert filtri_fondati("dispnea nei diabetici", filtri(("diabete", 0))) == {}


def test_filtri_in_conflitto_scartati():
    domanda = "dispnea nei diabetici e nei non diabetici"

    assert filtri_fondati(domanda, filtri(("diabete", 1), ("diabete", 0))) == {}


def test_sesso_solo_se_richiesto():
    assert sesso_fondato("cefalea nelle donne", "F") == "F"
    assert sesso_fondato("cefalea", "F") is None


def test_citazioni_normalizzate():
    assert normalizza_citazioni("Dispnea [1, 3] e edemi [2].") == (
        "Dispnea [1][3] e edemi [2].", [1, 3, 2]
    )


def test_risposta_con_fonti(indice):
    llm = LLMFinto(
        PianoNote=[PIANO_DISPNEA],
        RispostaGenerata=[{"sufficiente": True, "risposta": "Dispnea da sforzo riferita [1], a volte negata [2]."}]
    )

    risposta = rispondi_note("Come viene descritta la dispnea nei diabetici?", indice, llm)

    assert risposta.esito == "risposta"
    assert [f.numero for f in risposta.fonti] == [1, 2]
    assert all("P" not in f.intestazione for f in risposta.fonti)

    contesto = llm.chiamate[1][1]
    assert "[1]" in contesto and "Nota:" in contesto
    assert not re.search(r"\bP\d+\b|\bV\d+", contesto)  # nessun identificativo al modello
    assert llm.chiamate[1][2]["num_ctx"] == 8192


def test_citazione_inesistente_richiede_nuovo_tentativo(indice):
    llm = LLMFinto(
        PianoNote=[PIANO_DISPNEA],
        RispostaGenerata=[
            {"sufficiente": True, "risposta": "Dispnea frequente [42]."},
            {"sufficiente": True, "risposta": "Senza citazioni."},
        ]
    )

    with pytest.raises(RispostaNonValida):
        rispondi_note("dispnea nei diabetici", indice, llm)

    assert len(llm.chiamate) == 3


def test_evidenze_insufficienti(indice):
    llm = LLMFinto(
        PianoNote=[PIANO_DISPNEA],
        RispostaGenerata=[{"sufficiente": False, "risposta": ""}]
    )

    risposta = rispondi_note("dispnea nei diabetici", indice, llm)

    assert (risposta.esito, risposta.testo, risposta.fonti) == (
        "insufficiente", EVIDENZE_INSUFFICIENTI, []
    )


def test_risposta_citata_accettata_anche_se_giudicata_insufficiente(indice):
    llm = LLMFinto(
        PianoNote=[PIANO_DISPNEA],
        RispostaGenerata=[{"risposta": "Dispnea da sforzo [1].", "sufficiente": False}]
    )

    risposta = rispondi_note("dispnea nei diabetici", indice, llm)

    assert risposta.esito == "risposta"
    assert [f.numero for f in risposta.fonti] == [1]


def test_gruppo_sotto_soglia(indice):
    llm = LLMFinto(PianoNote=[{"ricerca": "dispnea", "filtri": [], "sesso": None}])

    risposta = rispondi_note("Come descrivono la dispnea nel 2018?", indice, llm)

    assert (risposta.esito, risposta.testo) == ("soglia", SOGLIA_NON_RAGGIUNTA)
    assert len(llm.chiamate) == 1  # nessuna nota passata al modello


# ------------------------------------------------------------------ assistente

def test_assistente_percorso_rag(indice):
    llm = LLMFinto(
        Instradamento=[{"percorso": "rag"}],
        PianoNote=[PIANO_DISPNEA],
        RispostaGenerata=[{"sufficiente": True, "risposta": "Dispnea da sforzo [1]."}]
    )
    assistente = AssistenteWINCARE(llm)
    assistente.indice = indice

    risposta = assistente.rispondi("Come viene descritta la dispnea nei diabetici?")

    assert risposta.percorso == "rag"
    assert len(risposta.fonti) == 1


def test_assistente_indice_assente(monkeypatch):
    def indice_assente(*_, **__):
        raise IndiceMancante("assente")

    monkeypatch.setattr("atlas.rag.indice.IndiceNote", indice_assente)

    assistente = AssistenteWINCARE(LLMFinto(Instradamento=[{"percorso": "rag"}]))
    risposta = assistente.rispondi("Cosa dicono le note sulla dispnea?")

    assert risposta.percorso == "errore"
    assert "python -m atlas.rag.indice" in risposta.testo


@pytest.mark.parametrize("messaggio", ["Ciao", "Grazie!", "Buongiorno, chi sei?", "ok grazie mille"])
def test_saluto_senza_modello(messaggio):
    llm = LLMFinto()  # nessuna risposta preparata: il modello non va chiamato
    risposta = AssistenteWINCARE(llm).rispondi(messaggio)

    assert risposta.percorso == "saluto"
    assert "ATLAS" in risposta.testo
    assert llm.chiamate == []


@pytest.mark.parametrize("domanda", [
    "Ciao, quanti pazienti sono diabetici?",
    "Come viene descritta la dispnea?",
])
def test_domanda_non_e_saluto(domanda):
    assert not e_saluto(domanda)
