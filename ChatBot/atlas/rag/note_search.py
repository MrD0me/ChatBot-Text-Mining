
"""Recupero e aggregazione delle evidenze testuali."""

from collections import Counter

from .note import VOCABOLARIO, PATTERN_CLINICO
from ..sql.query import SOGLIA_PRIVACY


def estrai_termini(testo):
    return {
        match.group().lower()
        for match in PATTERN_CLINICO.finditer(testo)
    }


def recupera_evidenze(indice, concetto):
    concetto = concetto.strip().lower()

    if concetto not in VOCABOLARIO:
        return None

    risultati = indice.cerca(concetto, top_k=50)

    per_paziente = {}

    for riga in risultati.itertuples(index=False):
        termini = estrai_termini(riga.testo_indice)

        if concetto not in termini:
            continue

        per_paziente.setdefault(
            riga.id_paziente, set()
        ).update(termini)

    if len(per_paziente) < SOGLIA_PRIVACY:
        return None

    conteggi = Counter(
        termine
        for termini in per_paziente.values()
        for termine in termini
        if termine != concetto
    )

    return {
        "concetto": concetto,
        "concetti_associati": sorted(
            termine
            for termine, n in conteggi.items()
            if n >= SOGLIA_PRIVACY
        )
    }
