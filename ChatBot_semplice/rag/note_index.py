
"""Indicizzazione lessicale e semantica delle note cliniche."""

import re

import numpy as np
import pandas as pd

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from .config import EMBEDDING_MODEL
from .note import carica_note, prepara_note


def tokenizza(testo):
    return re.findall(r"\w+(?:-\w+)*", testo.lower())


class IndiceNote:

    def __init__(self):
        self.note = prepara_note(carica_note())

        if self.note.empty:
            raise ValueError("Nessuna nota indicizzabile.")

        self.testi = self.note["testo_indice"].tolist()

        self.bm25 = BM25Okapi([
            tokenizza(testo)
            for testo in self.testi
        ])

        self.modello = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu",
            local_files_only=True
        )

        codici, testi_unici = pd.factorize(
            self.note["testo_indice"]
        )

        embedding_unici = self.modello.encode(
            testi_unici.tolist(),
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        self.embeddings = np.asarray(
            embedding_unici[codici],
            dtype=np.float32
        )

        self.n_testi_unici = len(testi_unici)
