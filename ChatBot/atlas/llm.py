
"""Generazione locale tramite Ollama."""

import json
from http.client import HTTPConnection, HTTPException

from pydantic import BaseModel


class ErroreLLM(Exception):
    """Errore durante la generazione."""


class RispostaNonValida(ErroreLLM):
    """Risposta JSON assente o non conforme."""


class OllamaLLM:
    """Generazione tramite Ollama in locale."""

    def __init__(self, modello: str = "qwen3:4b-instruct"):
        self.modello = modello

    def genera_json(
        self, system: str, user: str, schema: type[BaseModel],
        num_ctx: int = 4096
    ) -> dict:

        payload = {
            "model": self.modello,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ],
            "stream": False,
            "format": schema.model_json_schema(),
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": num_ctx
            }
        }

        conn = HTTPConnection(
            "127.0.0.1", 11434, timeout=180
        )

        try:
            conn.request(
                "POST",
                "/api/chat",
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}
            )

            risposta = conn.getresponse()
            corpo = risposta.read()

            if risposta.status != 200:
                raise ErroreLLM(
                    f"Ollama: errore HTTP {risposta.status}."
                )

        except (OSError, HTTPException) as e:
            raise ErroreLLM(
                "Impossibile comunicare con Ollama."
            ) from e

        finally:
            conn.close()

        try:
            dati = json.loads(corpo)
            testo = dati["message"]["content"]
            return schema.model_validate_json(testo).model_dump()

        except (ValueError, KeyError, TypeError) as e:
            raise RispostaNonValida(
                "Ollama non ha restituito un JSON conforme."
            ) from e
