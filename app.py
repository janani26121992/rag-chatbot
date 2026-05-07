import streamlit as st

from rag_pipeline import get_answer

st.title("📄 PDF RAG Chatbot By Janani Patil")

query = st.text_input("Ask your question")

if query:

    with st.spinner("Searching PDF..."):

        answer = get_answer(query)

        st.write(answer)