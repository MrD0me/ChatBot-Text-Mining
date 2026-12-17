"""Interfaccia locale ATLAS per il dataset WINCARE.

Avvio (dalla cartella di questo file):  streamlit run app.py
"""

import base64
import html
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import streamlit as st

from atlas.dataset import PERCORSO_CSV, PERCORSO_DB
from atlas.wincare import AssistenteWINCARE


ASSETS = Path(__file__).parent / "assets"
NOME_APP = "ATLAS"


st.set_page_config(
    page_title=f"{NOME_APP} · WINCARE",
    page_icon=":material/public:",
    layout="centered",
    initial_sidebar_state="collapsed"
)


def svg(nome: str, suffisso: str = "") -> str:
    """SVG di assets/ su una sola riga (il Markdown non deve vederci righe rientrate o vuote).

    Il suffisso rende unici gli id interni quando lo stesso disegno compare più volte.
    """
    testo = re.sub(r"<!--.*?-->", "", (ASSETS / nome).read_text(encoding="utf-8"), flags=re.S)
    testo = " ".join(riga.strip() for riga in testo.splitlines() if riga.strip())
    return (
        testo.replace('id="atlas-', f'id="atlas{suffisso}-')
        .replace("url(#atlas-", f"url(#atlas{suffisso}-")
    )


def data_uri(nome: str) -> str:
    dati = base64.b64encode((ASSETS / nome).read_bytes()).decode()
    return f'url("data:image/svg+xml;base64,{dati}")'


# Croce di vetro in alto a destra dello sfondo.
CROCE = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
    "<path d='M38 8h24a6 6 0 0 1 6 6v18h18a6 6 0 0 1 6 6v24a6 6 0 0 1-6 6H68v18a6 6 0 0 1-6 6H38"
    "a6 6 0 0 1-6-6V68H14a6 6 0 0 1-6-6V38a6 6 0 0 1 6-6h18V14a6 6 0 0 1 6-6z' "
    "fill='#ffffff' fill-opacity='.45' stroke='#c4d9f7' stroke-width='2.5'/></svg>"
)
CROCE = f'url("data:image/svg+xml;base64,{base64.b64encode(CROCE.encode()).decode()}")'

st.markdown(
    f"<style>:root{{--atlas-onde:{data_uri('onde.svg')};--atlas-croce:{CROCE};"
    f"--atlas-logo:{data_uri('logo.svg')}}}"
    f"{(ASSETS / 'style.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True
)


def icona(corpo: str) -> str:
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{corpo}</svg>'
    )


ICONA_DATABASE = icona(
    '<ellipse cx="12" cy="5" rx="8" ry="3"/>'
    '<path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>'
)
ICONA_GRAFICO = icona('<path d="M3 21h18M6 17v-5M11 17V7M16 17v-8"/>')
ICONA_NOTE = icona(
    '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>'
    '<path d="M14 3v5h5M9 13h6M9 17h4"/>'
)
ICONA_DIVIETO = icona('<circle cx="12" cy="12" r="9"/><path d="m5.6 5.6 12.8 12.8"/>')
ICONA_AVVISO = icona('<circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16h.01"/>')
ICONA_MODELLO = icona(
    '<path d="M10 3l1.6 4.4L16 9l-4.4 1.6L10 15l-1.6-4.4L4 9l4.4-1.6z"/>'
    '<path d="M18 14l.8 2.2L21 17l-2.2.8L18 20l-.8-2.2L15 17l2.2-.8z"/>'
)

# Come è stata ottenuta la risposta: etichetta, icona e classe della pillola sotto la risposta.
PERCORSI = {
    "sql": ("Dati delle visite · Text-to-SQL", ICONA_GRAFICO, ""),
    "rag": ("Note cliniche · RAG", ICONA_NOTE, ""),
    "saluto": ("ATLAS", ICONA_MODELLO, ""),
    "rifiuto": ("Richiesta non supportata", ICONA_DIVIETO, "rifiuto"),
    "errore": ("Errore", ICONA_AVVISO, "errore"),
}

# Domande del menu "Prova a chiedere": etichetta, icona e domanda inviata.
ESEMPI = [
    ("Quanti pazienti sono ipertesi?", ":material/group:",
     "Quanti pazienti sono ipertesi?"),
    ("Glicemia media dei diabetici per sesso", ":material/monitor_heart:",
     "Qual è la glicemia media nelle visite con diabete, suddivisa per sesso?"),
    ("Qual è il reddito medio dei pazienti?", ":material/block:",
     "Qual è il reddito medio dei pazienti?"),
    ("Sintomi nei pazienti con scompenso cardiaco", ":material/description:",
     "Quali sintomi vengono riportati nelle note dei pazienti con scompenso cardiaco?"),
    ("Note dei pazienti con fibrillazione atriale", ":material/description:",
     "Cosa emerge dalle note cliniche dei pazienti con fibrillazione atriale?"),
]

MODELLO = "Qwen3 4B · Ollama"


if not PERCORSO_CSV.is_file() or not PERCORSO_DB.is_file():
    st.error("Dataset o database locale non disponibile.")
    st.stop()


ss = st.session_state
ss.setdefault("assistente", None)
ss.setdefault("messaggi", [])
ss.setdefault("da_inviare", None)  # domanda scelta dal menu "Prova a chiedere"
ss.setdefault("mostra_query", False)  # query SQL sotto le risposte: spenta di default

if ss.assistente is None:
    ss.assistente = AssistenteWINCARE()


@st.cache_data(show_spinner=False)
def statistiche() -> tuple[int, int, str, str]:
    """Totali del dataset per la scheda nella barra laterale (database aperto in sola lettura)."""
    uri = f"{PERCORSO_DB.resolve().as_uri()}?mode=ro"

    with closing(sqlite3.connect(uri, uri=True)) as conn:
        return conn.execute(
            "SELECT COUNT(DISTINCT id_paziente), COUNT(*), "
            "MIN(substr(data_visita, 1, 4)), MAX(substr(data_visita, 1, 4)) FROM visite"
        ).fetchone()


def numero(n: int) -> str:
    return f"{n:,}".replace(",", ".")


# ===================================================================== azioni


def pulisci_chat():
    ss.messaggi = []


def scegli_esempio(domanda: str):
    ss.da_inviare = domanda


# ===================================================================== rendering


def mostra_risposta(m: dict) -> None:
    etichetta, simbolo, classe = PERCORSI[m["percorso"]]

    # Rifiuti, errori e risultati nascosti per privacy hanno un aspetto più discreto.
    if m["percorso"] in ("rifiuto", "errore") or m["testo"].startswith("Non "):
        st.markdown(f'<div class="non-risposta">{html.escape(m["testo"])}</div>', unsafe_allow_html=True)
    else:
        st.markdown(m["testo"])

    fonti = m.get("fonti") or []
    if fonti:
        with st.expander(f"Fonti · {len(fonti)} note cliniche", icon=":material/description:"):
            st.markdown(
                "".join(
                    f'<div class="fonte"><span class="numero">[{f["numero"]}]</span>'
                    f'<span class="chi">{html.escape(f["intestazione"])}</span>'
                    f'<div class="estratto">{html.escape(f["estratto"])}</div></div>'
                    for f in fonti
                ),
                unsafe_allow_html=True
            )

    # La query eseguita si mostra solo se attivata nelle impostazioni (finestra "?").
    if ss.mostra_query and m.get("query"):
        with st.expander("Query SQL eseguita", icon=":material/code:"):
            st.code(m["query"], language="sql", wrap_lines=True)

    secondi = f'{m["secondi"]:.1f}'.replace(".", ",")
    st.markdown(
        f'<div class="piede-risposta"><span class="percorso {classe}">{simbolo}{etichetta}</span>'
        f'<span class="meta">{secondi} s</span></div>',
        unsafe_allow_html=True
    )


def mostra_messaggio(m: dict) -> None:
    if m["ruolo"] == "user":
        with st.chat_message("user", avatar=":material/person:"):
            st.text(m["testo"])
    else:
        with st.chat_message("assistant", avatar=":material/public:"):
            mostra_risposta(m)


# ===================================================================== finestra dei dettagli


@st.dialog("Informazioni su ATLAS", width="medium")
def finestra_informazioni() -> None:
    pazienti, visite, primo_anno, ultimo_anno = statistiche()

    st.markdown(
        f'<div class="dataset"><div class="tessera">{ICONA_DATABASE}</div><div>'
        '<div class="titolo">Dataset WINCARE</div>'
        '<div class="descrizione">Visite e note cliniche anonimizzate, in sola lettura</div></div></div>'
        '<div class="numeri">'
        f'<div><b>{numero(pazienti)}</b><span>pazienti</span></div>'
        f'<div><b>{numero(visite)}</b><span>visite</span></div>'
        f'<div><b>{primo_anno}–{ultimo_anno}</b><span>periodo</span></div>'
        '</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sezione">Come risponde ATLAS</div><div class="percorsi">'
        f'<div><span class="icona">{ICONA_GRAFICO}</span><div><div class="t">Dati delle visite</div>'
        '<div class="d">Il modello traduce la domanda in una query SQL; ATLAS la controlla '
        '(solo risultati aggregati, almeno 10 pazienti) e la esegue in sola lettura.</div></div></div>'
        f'<div><span class="icona">{ICONA_NOTE}</span><div><div class="t">Note cliniche</div>'
        '<div class="d">Database vettoriale ChromaDB con embedding BGE-M3 e ricerca ibrida con BM25 '
        '(fusione RRF), filtrata sui dati codificati. Il modello legge le note recuperate e risponde '
        'citandole come fonti.</div></div></div>'
        f'<div><span class="icona">{ICONA_DIVIETO}</span><div><div class="t">Richieste non supportate</div>'
        '<div class="d">Se i dati non permettono di rispondere, ATLAS lo dice invece di inventare.</div>'
        '</div></div></div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="sezione">Privacy</div><div class="righe">'
        '<span class="k">Database</span><span class="v">SQLite in sola lettura</span>'
        '<span class="k">Dati delle visite</span><span class="v">Solo aggregati</span>'
        '<span class="k">Note cliniche</span><span class="v">Estratti senza identificativi, date al mese</span>'
        '<span class="k">Soglia minima</span><span class="v">10 pazienti distinti</span>'
        '<span class="k">Esecuzione</span><span class="v">Locale, senza servizi esterni</span>'
        '</div>',
        unsafe_allow_html=True
    )
    st.markdown('<div class="sezione">Impostazioni</div>', unsafe_allow_html=True)
    mostra = st.toggle("Mostra la query SQL sotto le risposte", value=ss.mostra_query)

    if mostra != ss.mostra_query:
        ss.mostra_query = mostra
        st.rerun()  # chiude la finestra e aggiorna le risposte già in pagina

    st.markdown(
        '<div class="piede">Text Mining · UniNa DIETI — A.A. 2026/2027</div>',
        unsafe_allow_html=True
    )


# ===================================================================== casella e comandi


def casella_domanda() -> str | None:
    """Casella di domanda con il fumetto a sinistra, che apre il menu degli esempi."""
    with st.container(key="casella"):
        domanda = st.chat_input(f"Chiedi qualcosa ad {NOME_APP}…", key="domanda")

        with st.popover("", icon=":material/chat_bubble:", key="esempi", help="Prova a chiedere"):
            st.markdown('<div class="sezione primo">Prova a chiedere</div>', unsafe_allow_html=True)

            for i, (etichetta, simbolo, testo) in enumerate(ESEMPI):
                st.button(
                    etichetta, icon=simbolo, key=f"esempio_{i}",
                    on_click=scegli_esempio, args=(testo,), width="stretch"
                )

    return domanda


def comandi_chat() -> None:
    """"Pulisci chat" e il modello in uso, centrati sotto la casella di domanda."""
    with st.container(horizontal=True, key="comandi", gap="small", vertical_alignment="center"):
        st.button(
            "Pulisci chat", icon=":material/delete_sweep:", key="pulisci",
            on_click=pulisci_chat, disabled=not ss.messaggi
        )

        # Solo un'indicazione del modello in uso: non si apre nessun menu.
        st.markdown(
            f'<div class="pillola-modello">{ICONA_MODELLO}{MODELLO}</div>',
            unsafe_allow_html=True, width="content"
        )


# ===================================================================== pulsante "?" in alto a destra

with st.container(key="aiuto"):
    if st.button("", icon=":material/question_mark:", key="apri_informazioni", help="Informazioni su ATLAS"):
        finestra_informazioni()


# ===================================================================== area principale

intro = None

if not ss.messaggi:
    # Pagina iniziale: la casella sta dentro un contenitore, quindi Streamlit la mostra
    # sotto il titolo invece che fissata in fondo alla pagina.
    intro = st.empty()

    with intro.container():
        st.markdown(
            f'<div class="atlas-hero"><div class="atlas-arte">{svg("hero.svg")}'
            f'<div class="atlas-marchio">{svg("logo.svg", "-hero")}'
            f'<div class="atlas-parola">{NOME_APP}</div><div class="atlas-linea"></div></div></div>'
            '<h1>Il tuo <span class="sfumato">assistente medico</span> intelligente.</h1>'
            '<p class="sottotitolo">Interroga le visite del dataset WINCARE e cerca nelle note cliniche, '
            'con risposte aggregate, anonime e verificabili.</p></div>',
            unsafe_allow_html=True
        )
        domanda = casella_domanda()
        comandi_chat()
else:
    with st.bottom:  # casella e comandi restano fissati in fondo alla pagina
        domanda = casella_domanda()
        comandi_chat()

    pazienti, visite, _, _ = statistiche()
    st.markdown(
        f'<div class="barra"><span class="titolo">{svg("logo.svg", "-barra")}{NOME_APP}</span>'
        f'<span class="contesto">Dataset WINCARE · {numero(pazienti)} pazienti · '
        f'{numero(visite)} visite</span></div>',
        unsafe_allow_html=True
    )

    for messaggio in ss.messaggi:
        mostra_messaggio(messaggio)


domanda = (domanda or ss.da_inviare or "").strip()
ss.da_inviare = None

if domanda:
    if intro is not None:
        intro.empty()  # la prima domanda prende il posto della pagina iniziale

    messaggio = {"ruolo": "user", "testo": domanda}
    ss.messaggi.append(messaggio)
    mostra_messaggio(messaggio)

    with st.chat_message("assistant", avatar=":material/public:"):
        etichetta = "ATLAS sta elaborando la domanda…"

        if ss.assistente.indice is None:
            etichetta += (
                " Se riguarda le note cliniche, la prima volta si apre il database vettoriale"
                " e si carica il modello di embedding: può servire qualche decina di secondi."
            )

        with st.status(etichetta, expanded=False):
            inizio = perf_counter()
            risposta = ss.assistente.rispondi(domanda)
            secondi = perf_counter() - inizio

    ss.messaggi.append({
        "ruolo": "assistant",
        "testo": risposta.testo,
        "percorso": risposta.percorso,
        "fonti": [asdict(f) for f in risposta.fonti],
        "query": risposta.query,
        "secondi": secondi
    })

    st.rerun()
