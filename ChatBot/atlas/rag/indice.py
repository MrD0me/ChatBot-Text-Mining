"""Database vettoriale delle note (ChromaDB) e ricerca ibrida.

Costruzione dell'indice, una volta sola (dalla cartella ChatBot):

    .\\.venv\\Scripts\\python.exe -m atlas.rag.indice

Gli embedding BGE-M3 vengono salvati con testo e metadati in
data/indice_note. All'avvio l'assistente apre l'indice dal disco,
ricostruisce BM25 dai testi salvati e cerca combinando:
- ricerca semantica in ChromaDB, con i filtri sui metadati;
- ricerca lessicale BM25 sulle stesse visite filtrate;
- Reciprocal Rank Fusion pesata delle due classifiche.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import chromadb
import numpy as np
import pandas as pd
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from ..sql.query import SOGLIA_PRIVACY
from .config import (
    CANDIDATI,
    COLLEZIONE,
    EMBEDDING_MODEL,
    FONTI,
    PERCORSO_INDICE,
    PESO_LESSICALE,
    PESO_SEMANTICO,
    RRF_K,
)
from .sigle import espandi


class IndiceMancante(OSError):
    """Il database vettoriale non è stato ancora costruito."""


def tokenizza(testo):
    return re.findall(r"\w+(?:-\w+)*", testo.lower())


def contributo_rrf(punteggi, validi):
    """1 / (k + rango) per i documenti validi; a pari punteggio, pari rango."""
    contributi = np.zeros(len(punteggi), dtype=np.float64)
    indici = np.flatnonzero(validi)

    if len(indici) == 0:
        return contributi

    _, inversi, conteggi = np.unique(
        -punteggi[indici],
        return_inverse=True,
        return_counts=True
    )

    posizioni = 1 + np.r_[0, np.cumsum(conteggi[:-1])]

    contributi[indici] = 1 / (RRF_K + posizioni[inversi])

    return contributi


def carica_modello(device="cpu"):
    from sentence_transformers import SentenceTransformer

    modello = SentenceTransformer(
        EMBEDDING_MODEL,
        device=device,
        local_files_only=True
    )
    # Le note sono brevi (massimo poche centinaia di token).
    modello.max_seq_length = 512

    return modello


def codifica(modello, testi, batch_size=32, barra=False):
    return np.asarray(
        modello.encode(
            list(testi),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=barra
        ),
        dtype=np.float32
    )


def _client(percorso):
    return chromadb.PersistentClient(
        path=str(percorso),
        settings=Settings(anonymized_telemetry=False)
    )


def costruisci_indice(documenti, percorso=PERCORSO_INDICE, modello=None, blocco=2000):
    """Calcola gli embedding e (ri)crea la collezione ChromaDB su disco."""
    if documenti.empty:
        raise ValueError("Nessuna nota da indicizzare.")

    if modello is None:
        import torch

        modello = carica_modello("cuda" if torch.cuda.is_available() else "cpu")

    # Note identiche (es. copiate tra visite) vengono codificate una volta.
    codici, unici = pd.factorize(documenti["testo"])
    embedding = codifica(modello, unici, barra=True)[codici]

    Path(percorso).mkdir(parents=True, exist_ok=True)
    client = _client(percorso)

    if COLLEZIONE in {c.name for c in client.list_collections()}:
        client.delete_collection(COLLEZIONE)

    collezione = client.create_collection(
        COLLEZIONE,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine", "ef_search": 200}},
        metadata={"modello": EMBEDDING_MODEL}
    )

    for inizio in range(0, len(documenti), blocco):
        parte = documenti.iloc[inizio:inizio + blocco]

        collezione.add(
            ids=parte["id"].tolist(),
            embeddings=embedding[inizio:inizio + blocco],
            documents=parte["testo"].tolist(),
            metadatas=parte["metadati"].tolist()
        )

    return {"note": len(documenti), "testi_distinti": len(unici)}


@dataclass
class Ricerca:
    """Esito di una ricerca: pazienti nel gruppo filtrato e note trovate."""

    pazienti_selezionati: int
    risultati: list = field(default_factory=list)


class IndiceNote:

    def __init__(self, percorso=PERCORSO_INDICE, modello=None):
        if not (Path(percorso) / "chroma.sqlite3").is_file():
            raise IndiceMancante(
                "Indice delle note non trovato: eseguire "
                "python -m atlas.rag.indice"
            )

        client = _client(percorso)

        if COLLEZIONE not in {c.name for c in client.list_collections()}:
            raise IndiceMancante("Collezione delle note assente.")

        self.collezione = client.get_collection(COLLEZIONE, embedding_function=None)

        dati = self.collezione.get(include=["documents", "metadatas"])

        self.ids = dati["ids"]
        self.testi = dati["documents"]
        self.metadati = dati["metadatas"]
        self.tabella = pd.DataFrame(self.metadati)
        self.posizione = {id_: i for i, id_ in enumerate(self.ids)}

        token = [tokenizza(t) for t in self.testi]
        self.bm25 = BM25Okapi(token)
        self.vocaboli = [set(t) for t in token]

        self.modello = modello if modello is not None else carica_modello()

    def __len__(self):
        return len(self.ids)

    # ------------------------------------------------------------- filtri

    def seleziona(self, filtri=None, sesso=None, anno=None):
        """Maschera booleana delle visite che rispettano i filtri."""
        maschera = np.ones(len(self.ids), dtype=bool)

        condizioni = dict(filtri or {})
        if sesso is not None:
            condizioni["sesso"] = sesso
        if anno is not None:
            condizioni["anno"] = anno

        for colonna, valore in condizioni.items():
            if colonna not in self.tabella.columns:
                return np.zeros(len(self.ids), dtype=bool)

            maschera &= (self.tabella[colonna] == valore).to_numpy()

        return maschera

    @staticmethod
    def where(filtri=None, sesso=None, anno=None):
        """Gli stessi filtri nel formato di ChromaDB."""
        condizioni = [{c: v} for c, v in (filtri or {}).items()]
        if sesso is not None:
            condizioni.append({"sesso": sesso})
        if anno is not None:
            condizioni.append({"anno": anno})

        if not condizioni:
            return None
        if len(condizioni) == 1:
            return condizioni[0]
        return {"$and": condizioni}

    # ------------------------------------------------------------- ricerca

    def cerca(self, testo, filtri=None, sesso=None, anno=None, k=FONTI,
              pesi=(PESO_SEMANTICO, PESO_LESSICALE)):
        if not testo.strip():
            raise ValueError("Testo di ricerca vuoto.")

        maschera = self.seleziona(filtri, sesso, anno)
        pazienti = int(self.tabella.loc[maschera, "id_paziente"].nunique()) if maschera.any() else 0

        # Gruppo troppo piccolo: nessuna nota viene recuperata.
        if pazienti < SOGLIA_PRIVACY:
            return Ricerca(pazienti)

        domanda = espandi(testo)
        token = tokenizza(domanda)

        # Ricerca semantica nel database vettoriale.
        embedding = codifica(self.modello, [domanda])[0]

        semantici = np.full(len(self.ids), -np.inf)
        trovati = self.collezione.query(
            query_embeddings=[embedding.tolist()],
            n_results=int(min(CANDIDATI, maschera.sum())),
            where=self.where(filtri, sesso, anno),
            include=["distances"]
        )
        for id_, distanza in zip(trovati["ids"][0], trovati["distances"][0]):
            semantici[self.posizione[id_]] = 1 - distanza

        validi_semantici = np.isfinite(semantici) & maschera

        # Ricerca lessicale: solo visite filtrate con almeno un termine in comune.
        termini = set(token)
        lessicali = np.asarray(self.bm25.get_scores(token), dtype=np.float64)
        condivisi = np.fromiter(
            (bool(termini & v) for v in self.vocaboli),
            dtype=bool,
            count=len(self.ids)
        )
        validi_lessicali = condivisi & maschera

        peso_semantico, peso_lessicale = pesi
        punteggi = (
            peso_semantico * contributo_rrf(semantici, validi_semantici)
            + peso_lessicale * contributo_rrf(lessicali, validi_lessicali)
        )

        # Un retriever con peso 0 non porta candidati (confronti in valutazione).
        candidati = np.flatnonzero(
            (validi_semantici & (peso_semantico > 0))
            | (validi_lessicali & (peso_lessicale > 0))
        )
        ordine = candidati[np.argsort(-punteggi[candidati], kind="stable")]

        # Al massimo una nota per paziente e nessun testo ripetuto.
        risultati, visti_pazienti, visti_testi = [], set(), set()

        for i in ordine:
            paziente = self.metadati[i]["id_paziente"]
            testo_nota = self.testi[i]

            if paziente in visti_pazienti or testo_nota in visti_testi:
                continue

            visti_pazienti.add(paziente)
            visti_testi.add(testo_nota)

            risultati.append({
                "id": self.ids[i],
                "testo": testo_nota,
                "metadati": self.metadati[i],
                "punteggio": float(punteggi[i])
            })

            if len(risultati) == k:
                break

        return Ricerca(pazienti, risultati)


def main():
    from .documenti import carica_documenti

    inizio = perf_counter()
    documenti = carica_documenti()
    print(f"Note da indicizzare: {len(documenti)}")

    esito = costruisci_indice(documenti)

    print(f"Testi distinti codificati: {esito['testi_distinti']}")
    print(f"Indice salvato in: {PERCORSO_INDICE}")
    print(f"Tempo: {perf_counter() - inizio:.1f} s")


if __name__ == "__main__":
    main()
