"""Espansione delle sigle nella domanda dell'utente (solo lato ricerca).

Le note non vengono modificate: se la domanda contiene una sigla si
aggiunge la forma estesa, e se contiene la forma estesa (o una sua
radice, es. "diabetici") si aggiunge la sigla. Così BM25 e gli embedding
trovano sia le note scritte con la sigla sia quelle scritte per esteso.
Sono incluse solo sigle con un significato non ambiguo in questo dominio.
"""

import re


# sigla, forma estesa, radici che nella domanda richiamano la sigla
GLOSSARIO = (
    ("IA", "ipertensione arteriosa", ("iperten", "iperteso", "ipertesa", "ipertesi")),
    ("DM2", "diabete mellito tipo 2", ("diabet",)),
    ("DM", "diabete mellito", ("diabet",)),
    ("FA", "fibrillazione atriale", ("fibrillazione",)),
    ("IMA", "infarto miocardico acuto", ("infart",)),
    ("PTCA", "angioplastica coronarica", ("angioplastic",)),
    ("CABG", "bypass aorto-coronarico", ("bypass",)),
    ("BPCO", "broncopneumopatia cronica ostruttiva", ("broncopneumopatia",)),
    ("IRC", "insufficienza renale cronica", ("insufficienza renale",)),
    ("TIA", "attacco ischemico transitorio", ("ischemico transitorio",)),
    ("ECG", "elettrocardiogramma", ("elettrocardiogramm",)),
    ("PA", "pressione arteriosa", ("pressione arteriosa", "pressori")),
    ("FC", "frequenza cardiaca", ("frequenza cardiaca",)),
    ("IVS", "ipertrofia ventricolare sinistra", ("ipertrofia ventricolare",)),
    ("TSA", "tronchi sovraortici", ("sovraortic",)),
    ("ABPM", "monitoraggio ambulatoriale della pressione", ("holter pressorio", "monitoraggio ambulatoriale")),
    ("HbA1c", "emoglobina glicata", ("glicata",)),
    ("FE", "frazione di eiezione", ("eiezione",)),
    ("IMT", "spessore intima-media", ("intima-media", "intima media")),
)


def espandi(domanda):
    """Restituisce la domanda con sigle e forme estese aggiunte in coda."""
    aggiunte = []
    minuscola = domanda.lower()

    for sigla, estesa, radici in GLOSSARIO:
        ha_sigla = re.search(rf"\b{re.escape(sigla)}\b", domanda) is not None
        ha_radice = any(r in minuscola for r in radici) or estesa in minuscola

        if ha_sigla and estesa not in minuscola:
            aggiunte.append(estesa)
        elif ha_radice and not ha_sigla:
            aggiunte.append(sigla)

    if not aggiunte:
        return domanda

    return f"{domanda} ({'; '.join(aggiunte)})"
