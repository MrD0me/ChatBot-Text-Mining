"""Parametri del RAG sulle note cliniche."""

from ..dataset import CARTELLA_DATA


EMBEDDING_MODEL = "BAAI/bge-m3"

# Database vettoriale ChromaDB salvato su disco (escluso da git con data/).
PERCORSO_INDICE = CARTELLA_DATA / "indice_note"
COLLEZIONE = "note_visite"

# Fusione delle classifiche semantica e lessicale.
RRF_K = 60
PESO_SEMANTICO = 0.8
PESO_LESSICALE = 0.2

# Risultati chiesti a ciascun retriever prima della fusione.
CANDIDATI = 100

# Note passate al modello generativo: al massimo una per paziente.
FONTI = 8

# Contesto di Qwen3 per la risposta RAG (domanda + note recuperate).
NUM_CTX = 8192
