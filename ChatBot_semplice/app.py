
"""Interfaccia locale ATLAS per il dataset WINCARE."""

from time import perf_counter

import streamlit as st

from rag.dataset import PERCORSO_CSV, PERCORSO_DB
from rag.wincare import AssistenteWINCARE


st.set_page_config(
    page_title="ATLAS — WINCARE",
    page_icon=":material/public:",
    layout="centered",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>

.block-container {
    max-width: 880px;
    padding-top: 3rem;
}

.atlas-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 24px;
}

.atlas-brand-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 44px;
    height: 44px;
    border-radius: 14px;
    background: linear-gradient(135deg, #639cf5, #245bc4);
    color: white;
    box-shadow: 0 4px 12px #245bc425;
}

.atlas-brand-name {
    font-size: 24px;
    font-weight: 750;
    letter-spacing: 3px;
    color: #142749;
}

.atlas-brand-subtitle {
    font-size: 11px;
    letter-spacing: 2px;
    color: #64748b;
}

.atlas-hero {
    text-align: center;
    padding: 18px 0 28px;
}

.atlas-globe {
    width: 146px;
    height: 146px;
    margin: 0 auto 12px;
    filter: drop-shadow(0 10px 24px #245bc418);
}

.atlas-eyebrow {
    font-size: 12px;
    letter-spacing: 4px;
    font-weight: 700;
    color: #3977cf;
    margin-bottom: 12px;
}

.atlas-heading {
    font-size: clamp(30px, 5vw, 46px);
    font-weight: 750;
    letter-spacing: -1.8px;
    line-height: 1.2;
    color: #142749;
    margin-bottom: 14px;
}

.atlas-heading span {
    color: #3977cf;
}

.atlas-description {
    font-size: 16px;
    line-height: 1.7;
    color: #64748b;
    max-width: 540px;
    margin: auto;
}

.st-key-suggerimenti button {
    background: #ffffff;
    border: 1px solid #dce4ef;
    border-radius: 16px;
    min-height: 82px;
    padding: 16px;
    text-align: left;
    justify-content: flex-start;
    box-shadow: 0 3px 10px #14274906;
    transition: all 0.18s ease;
}

.st-key-suggerimenti button:hover {
    background: #f0f6ff;
    border-color: #639cf5;
    box-shadow: 0 5px 16px #245bc412;
}

.atlas-local {
    color: #28775c;
    font-size: 13px;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 8px;
}

.atlas-dot {
    width: 8px;
    height: 8px;
    background: #36a57b;
    border-radius: 50%;
}

.atlas-footer {
    text-align: center;
    font-size: 12px;
    color: #64748b;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)


LOGO = """
<svg width="26" height="26" viewBox="0 0 32 32"
     fill="none" stroke="currentColor" stroke-width="1.5">
    <circle cx="16" cy="16" r="13"/>
    <ellipse cx="16" cy="16" rx="6" ry="13"/>
    <path d="M3 16H29 M16 3V29"/>
    <ellipse cx="16" cy="16" rx="13" ry="6"/>
</svg>
"""


GLOBO = """
<svg class="atlas-globe" viewBox="0 0 160 160"
     xmlns="http://www.w3.org/2000/svg">

    <defs>
        <radialGradient id="globo" cx="30%" cy="25%" r="80%">
            <stop offset="0%" stop-color="#e2efff"/>
            <stop offset="50%" stop-color="#8ab7fa"/>
            <stop offset="100%" stop-color="#3977cf"/>
        </radialGradient>
    </defs>

    <circle cx="80" cy="80" r="66" fill="#eaf1fc"/>

    <circle cx="80" cy="80" r="49"
            fill="url(#globo)"
            stroke="#639cf5"/>

    <g fill="none" stroke="#ffffff"
       stroke-width="1" opacity=".8">

        <ellipse cx="80" cy="80" rx="19" ry="49"/>
        <ellipse cx="80" cy="80" rx="36" ry="49"/>
        <ellipse cx="80" cy="80" rx="49" ry="19"/>
        <ellipse cx="80" cy="80" rx="49" ry="36"/>
        <path d="M31 80H129 M80 31V129"/>
    </g>

    <ellipse cx="80" cy="80" rx="74" ry="25"
             transform="rotate(-27 80 80)"
             fill="none" stroke="#245bc4"
             stroke-width="2"/>

    <circle cx="140" cy="47" r="5" fill="#3977cf"/>

    <path d="M40 82H59L69 63L83 101L94 76H120"
          fill="none" stroke="#ffffff"
          stroke-width="3"
          stroke-linejoin="round"
          stroke-linecap="round"/>

</svg>
"""

LOGO = " ".join(LOGO.split())
GLOBO = " ".join(GLOBO.split())

if not PERCORSO_CSV.is_file() or not PERCORSO_DB.is_file():
    st.error("Dataset o database locale non disponibile.")
    st.stop()


if "assistente" not in st.session_state:
    st.session_state.assistente = AssistenteWINCARE()

if "messaggi" not in st.session_state:
    st.session_state.messaggi = []


PERCORSI = {
    "sql": "Text-to-SQL",
    "rag": "RAG",
    "rifiuto": "Richiesta non supportata",
    "errore": "Errore"
}


def nuova_chat():
    st.session_state.messaggi = []


def mostra_messaggio(messaggio):
    utente = messaggio["ruolo"] == "user"

    avatar = (
        ":material/person:"
        if utente
        else ":material/public:"
    )

    with st.chat_message(messaggio["ruolo"], avatar=avatar):
        if utente:
            st.text(messaggio["testo"])
        else:
            st.markdown(messaggio["testo"])

            st.caption(
                f'{PERCORSI[messaggio["percorso"]]} · '
                f'{messaggio["secondi"]:.2f} s'
            )


with st.sidebar:
    st.markdown(f"""
<div class="atlas-brand">
    <div class="atlas-brand-icon">{LOGO}</div>
    <div>
        <div class="atlas-brand-name">ATLAS</div>
        <div class="atlas-brand-subtitle">WINCARE</div>
    </div>
</div>
""", unsafe_allow_html=True)

    st.button(
        "Nuova chat",
        icon=":material/add:",
        width="stretch",
        on_click=nuova_chat
    )

    st.divider()

    st.caption("CONFIGURAZIONE")

    st.markdown(":material/memory: **Modello generativo**")
    st.caption("Qwen3 4B · Ollama")

    st.markdown(":material/database: **Database**")
    st.caption("SQLite · Sola lettura")

    st.markdown(":material/search: **Retrieval ibrido**")
    st.caption("BM25 + BGE-M3 + RRF")

    st.markdown(":material/shield: **Privacy**")
    st.caption("Soglia minima di 10 pazienti distinti")

    st.divider()

    st.markdown("""
<div class="atlas-local">
    <span class="atlas-dot"></span>
    Esecuzione locale
</div>
""", unsafe_allow_html=True)

    st.caption(
        "Una nuova chat non azzera i controlli di privacy."
    )

    st.divider()

    st.caption("Text Mining · UniNa")
    st.caption("DIETI — A.A. 2026/2027")


domanda_suggerita = None
intro = None


if not st.session_state.messaggi:
    intro = st.empty()

    with intro.container():
        st.markdown(f"""
<div class="atlas-hero">
    {GLOBO}
    <div class="atlas-eyebrow">ATLAS — WINCARE</div>
    <div class="atlas-heading">
        Interroga i tuoi <span>dati.</span>
    </div>
    <div class="atlas-description">
        Esplora il dataset WINCARE attraverso
        il linguaggio naturale.
    </div>
</div>
""", unsafe_allow_html=True)

        with st.container(key="suggerimenti"):
            col1, col2 = st.columns(2)

            with col1:
                st.caption("PAZIENTI")

                if st.button(
                    "Quanti pazienti sono ipertesi?",
                    icon=":material/group:",
                    width="stretch",
                    key="suggerimento_1"
                ):
                    domanda_suggerita = (
                        "Quanti pazienti sono ipertesi?"
                    )

                st.caption("ANALISI TEMPORALE")

                if st.button(
                    "Quanti pazienti sono stati visitati nel 2020?",
                    icon=":material/calendar_month:",
                    width="stretch",
                    key="suggerimento_2"
                ):
                    domanda_suggerita = (
                        "Quanti pazienti sono stati visitati nel 2020?"
                    )

            with col2:
                st.caption("STATISTICHE")

                if st.button(
                    "Qual è la pressione sistolica media?",
                    icon=":material/bar_chart:",
                    width="stretch",
                    key="suggerimento_3"
                ):
                    domanda_suggerita = (
                        "Qual è la pressione sistolica media?"
                    )

                st.caption("NOTE CLINICHE")

                if st.button(
                    "Quali concetti sono associati alla dispnea?",
                    icon=":material/description:",
                    width="stretch",
                    key="suggerimento_4"
                ):
                    domanda_suggerita = (
                        "Quali concetti ricorrono nelle note "
                        "che menzionano la dispnea?"
                    )

        st.markdown("""
<div class="atlas-footer">
    Text-to-SQL · RAG · Risultati aggregati
</div>
""", unsafe_allow_html=True)

else:
    for messaggio in st.session_state.messaggi:
        mostra_messaggio(messaggio)


domanda = st.chat_input("Chiedi ad ATLAS...")

domanda = (domanda_suggerita or domanda or "").strip()


if domanda:
    if intro is not None:
        intro.empty()

    messaggio = {
        "ruolo": "user",
        "testo": domanda
    }

    st.session_state.messaggi.append(messaggio)
    mostra_messaggio(messaggio)

    with st.spinner("ATLAS sta elaborando la domanda..."):
        inizio = perf_counter()

        risposta = st.session_state.assistente.rispondi(domanda)

        secondi = perf_counter() - inizio

    messaggio = {
        "ruolo": "assistant",
        "testo": risposta.testo,
        "percorso": risposta.percorso,
        "secondi": secondi
    }

    st.session_state.messaggi.append(messaggio)
    mostra_messaggio(messaggio)

    st.rerun()
