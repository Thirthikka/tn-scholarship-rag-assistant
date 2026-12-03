import os
import json
import streamlit as st
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="TN Scholarship RAG Assistant", page_icon="🎓", layout="centered")
st.title("🎓 Tamil Nadu State Scholarship Assistant")
st.caption("Ask about eligibility criteria, income limits, benefits, and required documents across TN State Scholarship schemes.")

@st.cache_resource
def build_rag_chain():
    with open("TN State Scholarships Dataset.json", "r", encoding="utf-8") as f:
        schemes = json.load(f)

    docs = [
        Document(
            page_content=json.dumps(item, indent=2, ensure_ascii=False),
            metadata={
                "scheme_id": item.get("scheme_id", ""),
                "scheme_name": item.get("scheme_name", ""),
                "target_community": ", ".join(item.get("target_community", [])),
            },
        )
        for item in schemes
    ]

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)

    template = """You are a helpful guidance advisor for the Tamil Nadu State Scholarship Portal.
Answer the user's question based STRICTLY on the provided context below.
Format the response clearly using bullet points for eligibility, benefits, and required documents when applicable.
If the information is not present in the context, say "This detail is not mentioned in the provided scholarship document."

Context:
{context}

Question: {question}

Helpful Answer:"""

    prompt = PromptTemplate.from_template(template)
    format_docs = lambda d: "\n\n---\n\n".join(doc.page_content for doc in d)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

rag_chain = build_rag_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Quick test buttons on first load
if not st.session_state.messages:
    st.markdown("**Try a sample question:**")
    col1, col2 = st.columns(2)
    sample_q = None
    if col1.button("ST scholarships in private colleges"):
        sample_q = "Which scholarships can an ST student apply for in private colleges, and what documents are required?"
    if col2.button("BC/BCM income limit & benefits"):
        sample_q = "What is the income limit and benefits for BC/BCM students in private self-financing colleges?"
    if sample_q:
        st.session_state.pending_prompt = sample_q

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask a question about TN State Scholarships...")
prompt_to_run = user_input or st.session_state.pop("pending_prompt", None)

if prompt_to_run:
    st.session_state.messages.append({"role": "user", "content": prompt_to_run})
    with st.chat_message("user"):
        st.markdown(prompt_to_run)

    with st.chat_message("assistant"):
        with st.spinner("Searching scholarship guidelines..."):
            answer = rag_chain.invoke(prompt_to_run)
            st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
