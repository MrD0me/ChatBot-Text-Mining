
"""Parametri del sistema RAG."""

# Embedding e chunking
EMBEDDING_MODEL = "BAAI/bge-m3"
MAX_TOKEN = 450
OVERLAP = 75

# Retrieval ibrido
TOP_K = 4
RRF_K = 60
PESO_SEMANTICO = 0.8
PESO_LESSICALE = 0.2

NON_SO = "Non ho informazioni sufficienti nei documenti forniti."
