
import json
from unittest.mock import Mock, patch

from rag.llm import OllamaLLM
from rag.chat import RispostaLLM


def test_ollama_locale():
    attesa = {
        "risposta": "Risposta di prova [DOC_A]",
        "fonti": ["DOC_A"]
    }

    with patch("rag.llm.HTTPConnection") as connessione:
        risposta = Mock()
        risposta.status = 200
        risposta.read.return_value = json.dumps({
            "message": {
                "content": json.dumps(attesa)
            }
        }).encode("utf-8")

        connessione.return_value.getresponse.return_value = risposta

        llm = OllamaLLM()
        risultato = llm.genera_json(
            "Rispondi usando le fonti.",
            "Domanda di prova",
            RispostaLLM
        )

        assert risultato == attesa

        connessione.assert_called_once_with(
            "127.0.0.1", 11434, timeout=180
        )