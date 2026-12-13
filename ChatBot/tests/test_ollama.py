
import json
from unittest.mock import patch

import pytest
from pydantic import BaseModel, ConfigDict

from atlas.llm import OllamaLLM, ErroreLLM, RispostaNonValida


class RispostaTest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    risposta: str


@pytest.fixture
def connessione():
    with patch("atlas.llm.HTTPConnection") as mock_conn:
        yield mock_conn


def imposta_risposta(mock_conn, contenuto, status=200):
    risposta = mock_conn.return_value.getresponse.return_value
    risposta.status = status

    risposta.read.return_value = json.dumps({
        "message": {"content": contenuto}
    }).encode("utf-8")


def genera():
    return OllamaLLM().genera_json(
        "Rispetta lo schema JSON.",
        "Domanda di test",
        RispostaTest
    )


def test_ollama_locale(connessione):
    imposta_risposta(
        connessione,
        '{"risposta": "Test riuscito"}'
    )

    assert genera() == {"risposta": "Test riuscito"}

    connessione.assert_called_once_with(
        "127.0.0.1", 11434, timeout=180
    )

    conn = connessione.return_value
    richiesta = conn.request.call_args
    payload = json.loads(richiesta.kwargs["body"])

    assert richiesta.args == ("POST", "/api/chat")
    assert payload["format"] == RispostaTest.model_json_schema()
    assert payload["options"]["seed"] == 42
    assert payload["options"]["temperature"] == 0
    assert payload["stream"] is False

    conn.close.assert_called_once()


@pytest.mark.parametrize("contenuto", [
    "Non sono un JSON",
    '{}',
    '{"risposta": "OK", "extra": 1}'
])
def test_json_non_conforme(connessione, contenuto):
    imposta_risposta(connessione, contenuto)

    with pytest.raises(RispostaNonValida):
        genera()

    connessione.return_value.close.assert_called_once()


def test_errore_http(connessione):
    imposta_risposta(connessione, "", status=500)

    with pytest.raises(ErroreLLM, match="HTTP 500"):
        genera()

    connessione.return_value.close.assert_called_once()


def test_ollama_non_disponibile(connessione):
    connessione.return_value.request.side_effect = OSError()

    with pytest.raises(ErroreLLM, match="Impossibile comunicare"):
        genera()

    connessione.return_value.close.assert_called_once()
