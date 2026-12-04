
"""Interfaccia locale ATLAS per il dataset WINCARE."""

from time import perf_counter

import streamlit as st

from rag.dataset import PERCORSO_CSV, PERCORSO_DB
from rag.wincare import AssistenteWINCARE


st.set_page_config(
    page_title="ATLAS - WINCARE",
    page_icon="📊"
)

st.title("ATLAS — WINCARE")
st.caption("Consultazione aggregata del dataset clinico")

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


def mostra_messaggio(messaggio):
    with st.chat_message(messaggio["ruolo"]):
        if messaggio["ruolo"] == "user":
            st.text(messaggio["testo"])
        else:
            st.markdown(messaggio["testo"])

            st.caption(
                f'{PERCORSI[messaggio["percorso"]]} · '
                f'{messaggio["secondi"]:.2f} s'
            )


with st.sidebar:
    st.header("Configurazione")

    st.write("Modello: Qwen3 4B (Ollama)")
    st.write("Database: SQLite in sola lettura")
    st.write("Ricerca: BM25 + BGE-M3 + RRF")

    st.caption(
        "Risultati aggregati su almeno 10 pazienti distinti."
    )

    if st.button("Cancella chat"):
        st.session_state.messaggi = []

    st.caption(
        "La cancellazione della chat non azzera "
        "i controlli di privacy."
    )


for messaggio in st.session_state.messaggi:
    mostra_messaggio(messaggio)


domanda = st.chat_input(
    "Scrivi una domanda sul dataset WINCARE"
)

if domanda and domanda.strip():
    messaggio = {
        "ruolo": "user",
        "testo": domanda
    }

    st.session_state.messaggi.append(messaggio)
    mostra_messaggio(messaggio)

    with st.spinner("Elaborazione della domanda..."):
        inizio = perf_counter()

        risposta = st.session_state.assistente.rispondi(
            domanda
        )

        secondi = perf_counter() - inizio

    messaggio = {
        "ruolo": "assistant",
        "testo": risposta.testo,
        "percorso": risposta.percorso,
        "secondi": secondi
    }

    st.session_state.messaggi.append(messaggio)
    mostra_messaggio(messaggio)
