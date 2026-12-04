
"""Indicizzazione e ricerca ibrida delle note cliniche."""

import re

import numpy as np
import pandas as pd

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from .config import (
    EMBEDDING_MODEL,
    RRF_K,
    PESO_SEMANTICO,
    PESO_LESSICALE
)
from .note import carica_note, prepara_note


def tokenizza(testo):
    return re.findall(r"\w+(?:-\w+)*", testo.lower())


def contributo_rrf(punteggi, validi):
    contributi = np.zeros(len(punteggi), dtype=np.float64)
    indici = np.flatnonzero(validi)

    if len(indici) == 0:
        return contributi

    _, inversi, conteggi = np.unique(
        -punteggi[indici],
        return_inverse=True,
        return_counts=True
    )

    posizioni = 1 + np.r_[
        0, np.cumsum(conteggi[:-1])
    ]

    contributi[indici] = (
        1 / (RRF_K + posizioni[inversi])
    )

    return contributi


class IndiceNote:

    def __init__(self, note=None):
        if note is None:
            note = carica_note()

        self.note = prepara_note(note)

        if self.note.empty:
            raise ValueError("Nessuna nota indicizzabile.")

        self.testi = self.note["testo_indice"].tolist()

        self.token = [
            tokenizza(testo)
            for testo in self.testi
        ]

        self.bm25 = BM25Okapi(self.token)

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

    def cerca(self, domanda, top_k=50):
        if not domanda.strip():
            raise ValueError("Domanda vuota.")

        if top_k <= 0:
            raise ValueError("top_k deve essere positivo.")

        token_domanda = tokenizza(domanda)

        punteggi_bm25 = self.bm25.get_scores(
            token_domanda
        )

        termini = set(token_domanda)

        corrispondenze = np.array([
            bool(termini.intersection(token))
            for token in self.token
        ])

        embedding_domanda = self.modello.encode(
            [domanda],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )[0]

        punteggi_semantici = (
            self.embeddings @ embedding_domanda
        )

        punteggi = (
            PESO_SEMANTICO * contributo_rrf(
                punteggi_semantici,
                np.ones(len(self.note), dtype=bool)
            )
            + PESO_LESSICALE * contributo_rrf(
                punteggi_bm25,
                corrispondenze
            )
        )

        ordine = np.argsort(
            -punteggi,
            kind="stable"
        )

        risultati = self.note.iloc[ordine].copy()
        risultati["punteggio"] = punteggi[ordine]

        risultati = risultati.drop_duplicates(
            subset="id_paziente"
        )

        return risultati.head(top_k).reset_index(drop=True)
