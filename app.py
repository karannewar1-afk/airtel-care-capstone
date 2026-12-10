import json

import streamlit as st

import rag
from guards import guard
from mock_llm import FALLBACK, REFUSAL


@st.cache_resource
def load_choice():
    with open("outputs/rag_choice.json") as f:
        choice = json.load(f)
    rag.get_store(choice["strategy"])          # build the chunk store once
    return choice


st.title("Airtel Care Desk")
choice = load_choice()

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: " + decision
        st.warning(outcome)
    else:
        outcome = rag.answer(choice["strategy"], choice["k"], choice["threshold"], question)
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append((question, outcome))

st.sidebar.markdown("**History**")
for q, o in st.session_state.history:
    st.sidebar.markdown("**Q:** " + q + "  \n**A:** " + o)
    st.sidebar.divider()
