"""Valutazione del retrieval sulle note cliniche.

Per ogni ricerca di prova una nota recuperata è considerata pertinente se
il suo testo contiene il termine cercato (o una sua variante o sigla).
È una misura lessicale e quindi prudente: una nota pertinente che usa
parole diverse conta come errore, e il beneficio della ricerca semantica
è sottostimato.

Configurazioni confrontate sulle stesse ricerche:
- solo semantica (ChromaDB, BGE-M3);
- solo lessicale (BM25);
- ibrida con RRF pesata (configurazione dell'app).

Uso (dalla cartella ChatBot, dopo python -m atlas.rag.indice):

    .\\.venv\\Scripts\\python.exe -m valutazione.eval_rag
    .\\.venv\\Scripts\\python.exe -m valutazione.eval_rag --split

Con --split si costruisce un indice temporaneo con i soli pazienti
del sottoinsieme di test.
"""

import argparse
import json
import re
import tempfile
from statistics import mean
from time import perf_counter

from atlas.dataset import CARTELLA_DATA, carica_csv
from atlas.rag.config import FONTI, PESO_LESSICALE, PESO_SEMANTICO
from atlas.rag.documenti import costruisci_documenti
from atlas.rag.indice import IndiceNote, carica_modello, costruisci_indice
from valutazione.split import SEED, dividi_per_paziente


# Ricerca di prova -> espressione che rende pertinente una nota.
RICERCHE = {
    "dispnea": r"dispne",
    "dolore toracico": r"dolor\w* toracic|angor",
    "edemi declivi": r"edem",
    "cefalea": r"cefale",
    "cardiopalmo": r"cardiopalm|palpitaz",
    "fibrillazione atriale": r"fibrillazione atriale|\bFA\b",
    "scompenso cardiaco": r"scompenso",
    "ecocardiogramma": r"ecocardio",
    "holter pressorio": r"holter|abpm|monitoraggio",
    "dieta iposodica": r"dieta|iposodic|alimentar",
    "attività fisica": r"attivit\w* fisic|sport|cammin",
    "fumo di sigaretta": r"fum",
    "tosse da ACE-inibitore": r"tosse",
    "vertigini": r"vertigin",
    "astenia": r"astenia|stanchezza",
}

# Stesse condizioni descritte con parole che non compaiono nell'espressione
# di pertinenza: misurano il contributo della ricerca semantica.
PARAFRASI = {
    "fiato corto quando cammina": r"dispne",
    "gonfiore alle gambe": r"edem",
    "mal di testa": r"cefale",
    "batticuore": r"cardiopalm|palpitaz",
    "dolore al petto": r"dolor\w* toracic|angor",
    "cuore che batte in modo irregolare": r"fibrillazione atriale|\bFA\b|aritmi",
}

CONFIGURAZIONI = {
    "semantica": (1.0, 0.0),
    "lessicale": (0.0, 1.0),
    "ibrida 0,8/0,2": (0.8, 0.2),
    "ibrida": (PESO_SEMANTICO, PESO_LESSICALE),  # configurazione dell'app
}

TAGLI = (FONTI, 20)


def massimi_recuperabili(indice, ricerche=RICERCHE):
    """Per ogni ricerca, quante note pertinenti può restituire al massimo
    la ricerca (una per paziente, senza testi ripetuti)."""
    massimi = {}

    for ricerca, espressione in ricerche.items():
        pattern = re.compile(espressione, re.IGNORECASE)
        pazienti, testi = set(), set()

        for testo, meta in zip(indice.testi, indice.metadati):
            if pattern.search(testo):
                pazienti.add(meta["id_paziente"])
                testi.add(testo)

        massimi[ricerca] = min(len(pazienti), len(testi))

    return massimi


def valuta(indice, pesi, massimi, ricerche=RICERCHE):
    precisioni = {k: [] for k in TAGLI}
    normalizzate = {k: [] for k in TAGLI}
    reciproci, tempi, per_ricerca = [], [], {}

    for ricerca, espressione in ricerche.items():
        # Ricerche senza note pertinenti nell'archivio: non misurano il ranking.
        if massimi[ricerca] == 0:
            continue

        pattern = re.compile(espressione, re.IGNORECASE)

        inizio = perf_counter()
        risultati = indice.cerca(ricerca, k=max(TAGLI), pesi=pesi).risultati
        tempi.append(perf_counter() - inizio)

        pertinenti = [bool(pattern.search(r["testo"])) for r in risultati]

        for k in TAGLI:
            precisioni[k].append(sum(pertinenti[:k]) / k)
            normalizzate[k].append(sum(pertinenti[:k]) / min(k, massimi[ricerca]))

        primo = next((i for i, p in enumerate(pertinenti, 1) if p), None)
        reciproci.append(1 / primo if primo else 0.0)

        per_ricerca[ricerca] = round(
            sum(pertinenti[:FONTI]) / min(FONTI, massimi[ricerca]), 4
        )

    return {
        **{f"precision@{k}": round(mean(v), 4) for k, v in precisioni.items()},
        **{f"precision_norm@{k}": round(mean(v), 4) for k, v in normalizzate.items()},
        "mrr": round(mean(reciproci), 4),
        "tempo_medio_s": round(mean(tempi), 4),
        "precision_norm@fonti_per_ricerca": per_ricerca,
    }


def main(split=False, con_piano=False):
    if split:
        _, test = dividi_per_paziente(carica_csv())
        documenti = costruisci_documenti(test)

        print("Seed:", SEED)
        print("Pazienti test:", test["id_paziente"].nunique())

        cartella = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        import torch

        modello = carica_modello("cuda" if torch.cuda.is_available() else "cpu")
        inizio = perf_counter()
        costruisci_indice(documenti, percorso=cartella.name, modello=modello)
        print(f"Indice temporaneo costruito in {perf_counter() - inizio:.1f} s")
        indice = IndiceNote(cartella.name, modello=modello)

    else:
        inizio = perf_counter()
        indice = IndiceNote()
        print(f"Indice aperto in {perf_counter() - inizio:.1f} s")

    print("Note indicizzate:", len(indice))

    massimi = massimi_recuperabili(indice)
    escluse = [r for r, m in massimi.items() if m == 0]
    print(f"Ricerche valutate: {len(RICERCHE) - len(escluse)}/{len(RICERCHE)}")
    if escluse:
        print("Ricerche escluse (nessuna nota pertinente): " + ", ".join(escluse))

    risultati = {}

    for nome, pesi in CONFIGURAZIONI.items():
        risultati[nome] = valuta(indice, pesi, massimi)
        r = risultati[nome]

        print(
            f"\n{nome:>15}: "
            + "  ".join(f"P@{k} {r[f'precision@{k}']:.2%}" for k in TAGLI)
            + "  " + "  ".join(f"Pn@{k} {r[f'precision_norm@{k}']:.2%}" for k in TAGLI)
            + f"  MRR {r['mrr']:.3f}  tempo {r['tempo_medio_s']:.3f} s"
        )

    massimi_p = massimi_recuperabili(indice, PARAFRASI)
    parafrasi = {}
    print("\nParafrasi valutate: {}/{}".format(sum(1 for m in massimi_p.values() if m), len(PARAFRASI)))

    for nome, pesi in CONFIGURAZIONI.items():
        parafrasi[nome] = valuta(indice, pesi, massimi_p, PARAFRASI)
        r = parafrasi[nome]

        print(
            f"{nome:>15} (parafrasi): "
            + "  ".join(f"Pn@{k} {r[f'precision_norm@{k}']:.2%}" for k in TAGLI)
            + f"  MRR {r['mrr']:.3f}"
        )

    if con_piano:
        # Come nell'app: Qwen3 riscrive la domanda in italiano clinico prima della ricerca.
        from atlas.llm import OllamaLLM
        from atlas.rag.risposta import pianifica

        llm = OllamaLLM()
        riscritte = {}
        for domanda, espressione in PARAFRASI.items():
            piano = pianifica(f"Cosa scrivono i medici sul {domanda}?", llm)
            riscritte[piano["testo"] if piano else domanda] = espressione
            print(f"  piano: {domanda!r} -> {piano['testo'] if piano else None!r}")

        massimi_r = massimi_recuperabili(indice, riscritte)
        for nome, pesi in CONFIGURAZIONI.items():
            r = valuta(indice, pesi, massimi_r, riscritte)
            parafrasi[nome + " + piano"] = r
            print(
                f"{nome:>15} (parafrasi + piano): "
                + "  ".join(f"Pn@{k} {r[f'precision_norm@{k}']:.2%}" for k in TAGLI)
                + f"  MRR {r['mrr']:.3f}"
            )

    print("\nPrecision normalizzata @{} per ricerca (ibrida):".format(FONTI))
    for ricerca, valore in risultati["ibrida"]["precision_norm@fonti_per_ricerca"].items():
        print(f"  {ricerca}: {valore:.0%}")

    uscita = CARTELLA_DATA / ("risultati_rag_split.json" if split else "risultati_rag.json")
    uscita.write_text(
        json.dumps({"split": split, "configurazioni": risultati, "parafrasi": parafrasi}, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    print("\nRisultati salvati in", uscita)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        action="store_true",
        help="Valuta esclusivamente i pazienti di test."
    )
    parser.add_argument(
        "--con-piano",
        action="store_true",
        help="Valuta le parafrasi anche dopo la riscrittura del piano di ricerca (richiede Ollama)."
    )
    argomenti = parser.parse_args()
    main(split=argomenti.split, con_piano=argomenti.con_piano)
