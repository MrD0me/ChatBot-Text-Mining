"""Colonne della tabella visite che l'assistente può interrogare.

COSA FA QUESTO FILE
Elenca le colonne della tabella visite che si possono usare, ciascuna con una
descrizione in italiano. L'elenco serve in due punti:
  1. text_to_sql.py lo inserisce nelle istruzioni del modello (tramite
     descrivi_schema()), così il modello sa quali colonne esistono e cosa
     contengono;
  2. query.py lo usa come lista delle colonne permesse: una query che usa
     una colonna non elencata qui viene rifiutata.

ATTENZIONE: il modello legge queste descrizioni. Se si cambia un testo, il
modello può scrivere query diverse, quindi vanno rifatte le valutazioni.
"""


# Condizioni e terapie. Ogni colonna vale 1 se nella visita la condizione è
# registrata, 0 se non lo è. Es. "WHERE diabete = 1" = visite con diabete.
# A sinistra il nome della colonna nel database, a destra la descrizione.
COLONNE_BINARIE = {
    "ipertensione": "ipertensione",
    "diabete": "diabete",
    "dislipidemia": "dislipidemia",
    "cardiopatia_ischemica": "cardiopatia ischemica",
    "pregresso_infarto": "pregresso infarto",
    "fibrillazione_atriale": "fibrillazione atriale",
    "scompenso_cardiaco": "scompenso cardiaco",
    "insuff_renale_cronica": "insufficienza renale cronica",
    "pregresso_ictus": "pregresso ictus",
    "bpco": "BPCO",

    "tp_diur": "terapia con diuretici",
    "tp_beta": "terapia con beta-bloccanti",
    "tp_ace": "terapia con ACE-inibitori",
    "tp_sart": "terapia con sartani",
    "tp_ca": "terapia con calcio-antagonisti",
    "tp_alfa": "terapia con alfa-bloccanti",
    "tp_stat": "terapia con statine",
    "tp_antiagg": "terapia con antiaggreganti",
    "tp_antico": "terapia con anticoagulanti",
    "tp_antiar": "terapia con antiaritmici",
    "tp_orali": "terapia con antidiabetici orali",
    "tp_insul": "terapia con insulina",
    "tp_fibr": "terapia con fibrati",

    "cambio_terapia": "cambio di terapia",
}


# Misure e valori di laboratorio. Quando un valore non è stato misurato
# nella visita, la colonna è vuota (NULL).
COLONNE_NUMERICHE = {
    "eta_alla_visita": "età del paziente alla visita, in anni",
    "pas_mmhg": "pressione sistolica, in mmHg",
    "pad_mmhg": "pressione diastolica, in mmHg",
    "fc_bpm": "frequenza cardiaca, in bpm",
    "peso_kg": "peso, in kg",
    "altezza_cm": "altezza, in cm",
    "bmi": "indice di massa corporea (BMI)",
    "n_classi_farmaci": "numero di classi di farmaci assunti",
    "colesterolo_tot": "colesterolo totale",
    "ldl": "colesterolo LDL",
    "hdl": "colesterolo HDL",
    "trigliceridi": "trigliceridi",
    "glicemia": "glicemia",
    "hba1c": "emoglobina glicata (HbA1c)",
    "creatinina": "creatinina",
    "egfr": "filtrato glomerulare stimato (eGFR)",
    "potassio": "potassio",
    "emoglobina": "emoglobina",
    "acido_urico": "acido urico",
    "fe_ecocardio_pct": "frazione di eiezione all'ecocardiogramma, in %",
    "imt_carotideo_mm": "spessore intima-media carotideo, in mm",
}


# Le altre colonne: codice del paziente, data della visita e sesso.
# id_paziente si può usare solo per contare i pazienti (lo controlla query.py).
COLONNE_GENERALI = {
    "id_paziente": "codice anonimo del paziente; si usa solo dentro COUNT(DISTINCT id_paziente)",
    "data_visita": "mese della visita, testo nel formato 'AAAA-MM'; l'anno è substr(data_visita, 1, 4)",
    "sesso": "sesso registrato: 'M' oppure 'F'",
}


# Tutte le colonne permesse, unite in un unico dizionario: è la lista che
# query.py usa per decidere se una colonna si può usare.
COLONNE = {**COLONNE_GENERALI, **COLONNE_BINARIE, **COLONNE_NUMERICHE}


def descrivi_schema() -> str:
    """Scrive la descrizione della tabella da mettere nelle istruzioni del modello.

    Restituisce un testo con una riga per colonna, per esempio:
        - ipertensione: ipertensione (0/1: 1 = registrata nella visita)
        - pas_mmhg: pressione sistolica, in mmHg (NULL se non misurata)
    """
    righe = ["Tabella visite (una riga per visita; un paziente può avere più visite):"]

    # Per ogni gruppo di colonne si aggiunge in fondo alla riga una nota comune,
    # per esempio "(NULL se non misurata)" per tutte le misure.
    for gruppo, nota in (
        (COLONNE_GENERALI, ""),
        (COLONNE_BINARIE, " (0/1: 1 = registrata nella visita)"),
        (COLONNE_NUMERICHE, " (NULL se non misurata)"),
    ):
        for nome, descrizione in gruppo.items():
            righe.append(f"- {nome}: {descrizione}{nota}")

    return "\n".join(righe)
