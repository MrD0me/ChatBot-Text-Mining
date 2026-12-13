
"""Separazione riproducibile del dataset per paziente."""

import random

from atlas.dataset import carica_csv


SEED = 42
QUOTA_TEST = 0.20


def dividi_per_paziente(df):
    pazienti = sorted(df["id_paziente"].unique())

    generatore = random.Random(SEED)

    pazienti_test = set(
        generatore.sample(
            pazienti,
            round(len(pazienti) * QUOTA_TEST)
        )
    )

    maschera = df["id_paziente"].isin(pazienti_test)

    sviluppo = df.loc[~maschera].copy()
    test = df.loc[maschera].copy()

    return sviluppo, test


if __name__ == "__main__":
    df = carica_csv()

    sviluppo, test = dividi_per_paziente(df)

    sovrapposizione = (
        set(sviluppo["id_paziente"])
        & set(test["id_paziente"])
    )

    assert not sovrapposizione
    assert len(sviluppo) + len(test) == len(df)

    print("Seed:", SEED)
    print("Pazienti sviluppo:", sviluppo["id_paziente"].nunique())
    print("Pazienti test:", test["id_paziente"].nunique())
    print("Visite sviluppo:", len(sviluppo))
    print("Visite test:", len(test))
    print("Pazienti in comune:", len(sovrapposizione))
