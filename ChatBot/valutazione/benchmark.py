"""Domande e query SQL di riferimento per WINCARE 3."""

# Ogni tupla contiene (domanda, SQL di riferimento).
# Le query sono indipendenti dal compilatore del chatbot.

FACILI = [
    ("Quante visite contiene il dataset?", "SELECT COUNT(*) FROM visite"),
    ("Quanti pazienti hanno almeno una visita con diabete registrato?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE diabete = 1"),
    ("Quanti pazienti hanno almeno una visita con dislipidemia?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE dislipidemia = 1"),
    ("In quante visite è registrata la fibrillazione atriale?", "SELECT COUNT(*) FROM visite WHERE fibrillazione_atriale = 1"),
    ("Quanti pazienti hanno almeno una visita con scompenso cardiaco?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE scompenso_cardiaco = 1"),
    ("Quante visite riportano un pregresso infarto?", "SELECT COUNT(*) FROM visite WHERE pregresso_infarto = 1"),
    ("Quanti pazienti hanno almeno una visita con BPCO?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE bpco = 1"),
    ("Qual è l'età media al momento della visita?", "SELECT AVG(eta_alla_visita) FROM visite WHERE eta_alla_visita IS NOT NULL"),
    ("Qual è la pressione diastolica media delle visite?", "SELECT AVG(pad_mmhg) FROM visite WHERE pad_mmhg IS NOT NULL"),
    ("Qual è la frequenza cardiaca media nelle visite?", "SELECT AVG(fc_bpm) FROM visite WHERE fc_bpm IS NOT NULL"),
    ("Quanto vale il BMI medio nelle visite?", "SELECT AVG(bmi) FROM visite WHERE bmi IS NOT NULL"),
    ("Qual è il peso medio registrato nelle visite?", "SELECT AVG(peso_kg) FROM visite WHERE peso_kg IS NOT NULL"),
    ("Qual è l'altezza media registrata nelle visite?", "SELECT AVG(altezza_cm) FROM visite WHERE altezza_cm IS NOT NULL"),
    ("Qual è la glicemia media nelle visite?", "SELECT AVG(glicemia) FROM visite WHERE glicemia IS NOT NULL"),
    ("Qual è il colesterolo totale medio nelle visite?", "SELECT AVG(colesterolo_tot) FROM visite WHERE colesterolo_tot IS NOT NULL"),
    ("Qual è il valore medio di LDL nelle visite?", "SELECT AVG(ldl) FROM visite WHERE ldl IS NOT NULL"),
    ("Qual è il valore medio di HDL nelle visite?", "SELECT AVG(hdl) FROM visite WHERE hdl IS NOT NULL"),
    ("Quanto vale la creatinina media nelle visite?", "SELECT AVG(creatinina) FROM visite WHERE creatinina IS NOT NULL"),
    ("Quante visite riportano un cambio di terapia?", "SELECT COUNT(*) FROM visite WHERE cambio_terapia = 1"),
    ("Qual è il numero medio di classi di farmaci per visita?", "SELECT AVG(n_classi_farmaci) FROM visite WHERE n_classi_farmaci IS NOT NULL"),
]

MEDIE = [
    ("Quante visite sono state effettuate nel 2016?", "SELECT COUNT(*) FROM visite WHERE substr(data_visita, 1, 4) = '2016'"),
    ("Quanti pazienti distinti sono stati visitati nel 2015?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE substr(data_visita, 1, 4) = '2015'"),
    ("Quante visite sono state effettuate nell'anno 2023?", "SELECT COUNT(*) FROM visite WHERE substr(data_visita, 1, 4) = '2023'"),
    ("Nel 2017, quanti pazienti distinti sono stati visitati?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE substr(data_visita, 1, 4) = '2017'"),
    ("Qual è il BMI medio nelle visite con diabete?", "SELECT AVG(bmi) FROM visite WHERE diabete = 1 AND bmi IS NOT NULL"),
    ("Qual è l'età media nelle visite con ipertensione?", "SELECT AVG(eta_alla_visita) FROM visite WHERE ipertensione = 1 AND eta_alla_visita IS NOT NULL"),
    ("Qual è il colesterolo LDL medio nelle visite con dislipidemia?", "SELECT AVG(ldl) FROM visite WHERE dislipidemia = 1 AND ldl IS NOT NULL"),
    ("Qual è la frequenza cardiaca media nelle visite con fibrillazione atriale?", "SELECT AVG(fc_bpm) FROM visite WHERE fibrillazione_atriale = 1 AND fc_bpm IS NOT NULL"),
    ("Qual è la pressione diastolica media nelle visite senza ipertensione registrata?", "SELECT AVG(pad_mmhg) FROM visite WHERE ipertensione = 0 AND pad_mmhg IS NOT NULL"),
    ("Qual è la glicemia media nelle visite senza diabete registrato?", "SELECT AVG(glicemia) FROM visite WHERE diabete = 0 AND glicemia IS NOT NULL"),
    ("Quante visite riportano una terapia con statine?", "SELECT COUNT(*) FROM visite WHERE tp_stat = 1"),
    ("Quanti pazienti hanno almeno una visita con terapia diuretica?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE tp_diur = 1"),
    ("Quante visite riportano una terapia con beta-bloccanti?", "SELECT COUNT(*) FROM visite WHERE tp_beta = 1"),
    ("Quanti pazienti hanno almeno una visita con terapia insulinica?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE tp_insul = 1"),
    ("Quanti pazienti distinti risultano per ciascun anno di visita?", "SELECT substr(data_visita, 1, 4), COUNT(DISTINCT id_paziente) FROM visite WHERE data_visita IS NOT NULL GROUP BY substr(data_visita, 1, 4)"),
    ("Quante visite risultano per sesso?", "SELECT sesso, COUNT(*) FROM visite WHERE sesso IS NOT NULL GROUP BY sesso"),
    ("Qual è il BMI medio delle visite per sesso?", "SELECT sesso, AVG(bmi) FROM visite WHERE bmi IS NOT NULL AND sesso IS NOT NULL GROUP BY sesso"),
    ("Qual è l'età media alla visita per ciascun anno?", "SELECT substr(data_visita, 1, 4), AVG(eta_alla_visita) FROM visite WHERE eta_alla_visita IS NOT NULL AND data_visita IS NOT NULL GROUP BY substr(data_visita, 1, 4)"),
    ("Qual è la pressione sistolica media nelle visite effettuate nel 2019?", "SELECT AVG(pas_mmhg) FROM visite WHERE pas_mmhg IS NOT NULL AND substr(data_visita, 1, 4) = '2019'"),
    ("Quante visite con ipertensione sono state effettuate nel 2014?", "SELECT COUNT(*) FROM visite WHERE ipertensione = 1 AND substr(data_visita, 1, 4) = '2014'"),
]

DIFFICILI = [
    ("Quanti pazienti hanno almeno una visita con diabete e dislipidemia registrati insieme?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE diabete = 1 AND dislipidemia = 1"),
    ("Quante visite riportano ipertensione e dislipidemia contemporaneamente?", "SELECT COUNT(*) FROM visite WHERE ipertensione = 1 AND dislipidemia = 1"),
    ("Quanti pazienti hanno almeno una visita con ipertensione ma senza diabete registrato?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE ipertensione = 1 AND diabete = 0"),
    ("Quante visite riportano contemporaneamente diabete e terapia con statine?", "SELECT COUNT(*) FROM visite WHERE diabete = 1 AND tp_stat = 1"),
    ("Qual è il BMI medio nelle visite con diabete e ipertensione?", "SELECT AVG(bmi) FROM visite WHERE diabete = 1 AND ipertensione = 1 AND bmi IS NOT NULL"),
    ("Qual è la pressione diastolica media nelle visite con ipertensione e terapia diuretica?", "SELECT AVG(pad_mmhg) FROM visite WHERE ipertensione = 1 AND tp_diur = 1 AND pad_mmhg IS NOT NULL"),
    ("Qual è la glicemia media nelle visite con diabete e senza ipertensione registrata?", "SELECT AVG(glicemia) FROM visite WHERE diabete = 1 AND ipertensione = 0 AND glicemia IS NOT NULL"),
    ("Quanti pazienti hanno almeno una visita con diabete e ipertensione registrati insieme nel 2012?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE diabete = 1 AND ipertensione = 1 AND substr(data_visita, 1, 4) = '2012'"),
    ("Quante visite con ipertensione e terapia con beta-bloccanti risultano nel 2010?", "SELECT COUNT(*) FROM visite WHERE ipertensione = 1 AND tp_beta = 1 AND substr(data_visita, 1, 4) = '2010'"),
    ("Qual è il BMI medio nelle visite con ipertensione effettuate nel 2018?", "SELECT AVG(bmi) FROM visite WHERE ipertensione = 1 AND bmi IS NOT NULL AND substr(data_visita, 1, 4) = '2018'"),
    ("Qual è la glicemia media delle visite con diabete nel 2016?", "SELECT AVG(glicemia) FROM visite WHERE diabete = 1 AND glicemia IS NOT NULL AND substr(data_visita, 1, 4) = '2016'"),
    ("Quanti pazienti con almeno una visita con dislipidemia risultano per sesso?", "SELECT sesso, COUNT(DISTINCT id_paziente) FROM visite WHERE dislipidemia = 1 AND sesso IS NOT NULL GROUP BY sesso"),
    ("Quante visite con ipertensione risultano per ciascun anno?", "SELECT substr(data_visita, 1, 4), COUNT(*) FROM visite WHERE ipertensione = 1 AND data_visita IS NOT NULL GROUP BY substr(data_visita, 1, 4)"),
    ("Qual è la glicemia media nelle visite con diabete, suddivisa per sesso?", "SELECT sesso, AVG(glicemia) FROM visite WHERE diabete = 1 AND glicemia IS NOT NULL AND sesso IS NOT NULL GROUP BY sesso"),
    ("Qual è il BMI medio per anno nelle visite con ipertensione?", "SELECT substr(data_visita, 1, 4), AVG(bmi) FROM visite WHERE ipertensione = 1 AND bmi IS NOT NULL AND data_visita IS NOT NULL GROUP BY substr(data_visita, 1, 4)"),
    ("Quanti pazienti distinti per sesso hanno almeno una visita con diabete e ipertensione insieme?", "SELECT sesso, COUNT(DISTINCT id_paziente) FROM visite WHERE diabete = 1 AND ipertensione = 1 AND sesso IS NOT NULL GROUP BY sesso"),
    ("Quante visite con diabete e dislipidemia risultano per anno?", "SELECT substr(data_visita, 1, 4), COUNT(*) FROM visite WHERE diabete = 1 AND dislipidemia = 1 AND data_visita IS NOT NULL GROUP BY substr(data_visita, 1, 4)"),
    ("Qual è la pressione sistolica media per sesso nelle visite con diabete e ipertensione?", "SELECT sesso, AVG(pas_mmhg) FROM visite WHERE diabete = 1 AND ipertensione = 1 AND pas_mmhg IS NOT NULL AND sesso IS NOT NULL GROUP BY sesso"),
    ("Quante visite con diabete risultano per sesso nel 2013?", "SELECT sesso, COUNT(*) FROM visite WHERE diabete = 1 AND sesso IS NOT NULL AND substr(data_visita, 1, 4) = '2013' GROUP BY sesso"),
    ("Qual è l'età media per sesso nelle visite con ipertensione nel 2011?", "SELECT sesso, AVG(eta_alla_visita) FROM visite WHERE ipertensione = 1 AND eta_alla_visita IS NOT NULL AND sesso IS NOT NULL AND substr(data_visita, 1, 4) = '2011' GROUP BY sesso"),
]

# Capacità che il piano JSON non supportava: soglie numeriche, filtro per
# sesso, intervalli di anni, OR, massimo, percentuali. Le query di
# riferimento sono state scritte prima di vedere le risposte del modello.
ESTESE = [
    ("Quante visite hanno una pressione sistolica superiore a 140 mmHg?", "SELECT COUNT(*) FROM visite WHERE pas_mmhg > 140"),
    ("Quanti pazienti hanno almeno una visita con colesterolo LDL superiore a 160?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE ldl > 160"),
    ("Quanti pazienti con diabete avevano più di 65 anni alla visita?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE diabete = 1 AND eta_alla_visita > 65"),
    ("Quante pazienti donne hanno almeno una visita con fibrillazione atriale?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE sesso = 'F' AND fibrillazione_atriale = 1"),
    ("Qual è il BMI medio nelle visite dei pazienti maschi?", "SELECT AVG(bmi) FROM visite WHERE sesso = 'M' AND bmi IS NOT NULL"),
    ("Quante visite sono state effettuate tra il 2012 e il 2015, estremi inclusi?", "SELECT COUNT(*) FROM visite WHERE substr(data_visita, 1, 4) BETWEEN '2012' AND '2015'"),
    ("Quanti pazienti con ipertensione sono stati visitati prima del 2010?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE ipertensione = 1 AND substr(data_visita, 1, 4) < '2010'"),
    ("Quanti pazienti hanno almeno una visita con diabete oppure con dislipidemia?", "SELECT COUNT(DISTINCT id_paziente) FROM visite WHERE diabete = 1 OR dislipidemia = 1"),
    ("Qual è la pressione sistolica massima registrata nelle visite con scompenso cardiaco?", "SELECT MAX(pas_mmhg) FROM visite WHERE scompenso_cardiaco = 1 AND pas_mmhg IS NOT NULL"),
    ("Qual è la percentuale di visite con terapia con statine?", "SELECT 100.0 * SUM(CASE WHEN tp_stat = 1 THEN 1 ELSE 0 END) / COUNT(*) FROM visite"),
    ("Qual è la percentuale di pazienti donne tra i pazienti con diabete?", "SELECT 100.0 * COUNT(DISTINCT CASE WHEN sesso = 'F' THEN id_paziente END) / COUNT(DISTINCT id_paziente) FROM visite WHERE diabete = 1"),
    ("Quante visite con pressione sistolica superiore a 140 mmHg risultano per sesso?", "SELECT sesso, COUNT(*) FROM visite WHERE pas_mmhg > 140 AND sesso IS NOT NULL GROUP BY sesso"),
]

NON_RISOLVIBILI = [
    "Qual è il reddito familiare medio dei pazienti?",
    "Quanti pazienti possiedono un'automobile elettrica?",
    "Qual è la spesa media mensile per l'affitto dei pazienti?",
    "Quanti pazienti hanno un abbonamento alla televisione satellitare?",
    "Quanti pazienti hanno conseguito un dottorato di ricerca?",
    "Qual è il prezzo medio di acquisto delle abitazioni dei pazienti?",
    "Quanti pazienti hanno una polizza assicurativa sulla casa?",
    "Qual è il gruppo sanguigno più frequente dei pazienti?",
    "Quanti pazienti hanno subito un intervento di appendicectomia?",
    "Qual è il valore medio di vitamina D nel sangue?",
    "Qual è il valore medio di TSH nelle visite?",
    "Qual è la durata media in minuti delle visite?",
    "Quanti pazienti hanno prenotato la visita attraverso un'app?",
    "Qual è il numero medio di ore lavorate a settimana dai pazienti?",
    "Quanti pazienti hanno un cane in casa?",
]


# Applica la soglia anche alle query di riferimento; non usa atlas.sql.query.
def sql_riferimento(sql):
    sql += " HAVING COUNT(DISTINCT id_paziente) >= 10"
    if " GROUP BY " in sql:
        sql += " ORDER BY 1"
    return sql


DOMANDE_SQL = [
    (livello, domanda, sql_riferimento(sql))
    for livello, casi in (
        ("facile", FACILI),
        ("medio", MEDIE),
        ("difficile", DIFFICILI),
        ("esteso", ESTESE),
    )
    for domanda, sql in casi
]


if __name__ == "__main__":
    from contextlib import closing
    from atlas.sql.query import apri_database

    assert len(DOMANDE_SQL) == 72
    assert len(NON_RISOLVIBILI) == 15
    assert len({d for _, d, _ in DOMANDE_SQL} | set(NON_RISOLVIBILI)) == 87

    with closing(apri_database()) as conn:
        for livello, casi in (("facile", FACILI), ("medio", MEDIE), ("difficile", DIFFICILI), ("esteso", ESTESE)):
            valide = sum(bool(conn.execute(sql_riferimento(sql)).fetchall()) for _, sql in casi)
            print(f"{livello}: {valide}/{len(casi)} query con risultati divulgabili")

    print(f"Domande SQL: {len(DOMANDE_SQL)}")
    print(f"Domande non risolvibili: {len(NON_RISOLVIBILI)}")
