import streamlit as st

from llm import ask_llm
from rag import load_resources, retrieve

st.set_page_config(page_title="ShopEasy Support", page_icon="🛒")
st.title("🛒 ShopEasy Customer Support")
st.caption("Ask about shipping, returns, payments, products or your order (e.g. SE-10002).")

load_resources()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for source in sources:
                st.markdown(f"- {source}")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

question = st.chat_input("Type your question")

if question:
    history = list(st.session_state.messages)
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                chunks = retrieve(question, history)
                reply = ask_llm(question, chunks, history)
            sources = list(dict.fromkeys(f"{c['source']}: {c['section']}" for c in chunks))
        except Exception as error:
            print(f"Chat error: {error!r}")   # visible in the server logs only
            reply = "Sorry, something went wrong. Please try again or contact a human agent."
            sources = []
        st.markdown(reply)
        show_sources(sources)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources})
