import streamlit as st
from crawler import crawl_website
from text_processing import chunk_text
from vector_store import create_vector_store
from qa_chain import get_qa_chain

st.set_page_config(page_title="Website Chatbot")

st.title("🌐 Website-Based AI Chatbot")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

url = st.text_input("Enter Website URL")

if st.button("Index Website"):
    with st.spinner("Crawling website..."):
        text = crawl_website(url)
        chunks = chunk_text(text)
        vectordb = create_vector_store(chunks)
        st.session_state.qa_chain = get_qa_chain(vectordb)
    st.success("Website indexed successfully!")

query = st.text_input("Ask a question")

if query and "qa_chain" in st.session_state:
    result = st.session_state.qa_chain({
        "question": query,
        "chat_history": st.session_state.chat_history
    })

    answer = result["answer"]

    if not answer.strip():
        answer = "The answer is not available on the provided website."

    st.session_state.chat_history.append((query, answer))
    st.write("🤖", answer)
