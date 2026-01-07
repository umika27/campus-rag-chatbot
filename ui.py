import streamlit as st
from gpt4all import GPT4All
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

st.set_page_config(page_title="Campus RAG Chatbot")

st.title("🎓 Campus Regulations Chatbot")

@st.cache_resource
def load_models():
    embed = SentenceTransformer("all-MiniLM-L6-v2")
    llm = GPT4All("mistral-7b-instruct-v0.1.Q4_0.gguf")
    return embed, llm

@st.cache_resource
def load_documents_and_db():
    def load_pdf_text(path):
        reader = PdfReader(path)
        text = ""
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
        return text

    pdfs = [
        "Academic-Regulations.pdf",
        "Codeofconduct.pdf",
        "library-policy-2024.pdf",
        "Student-Code-of-Conduct.pdf",
    ]

    all_text = ""
    for p in pdfs:
        all_text += load_pdf_text(p)

    chunks = [c.strip() for c in all_text.split("\n") if len(c.strip()) > 50]

    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection("campus_bot")

    embed_model, _ = load_models()
    embeddings = embed_model.encode(chunks)

    for i, chunk in enumerate(chunks):
        collection.add(
            ids=[str(i)],
            documents=[chunk],
            embeddings=[embeddings[i]]
        )

    return collection

embed_model, llm = load_models()
collection = load_documents_and_db()

def answer_question(question):
    q_emb = embed_model.encode([question])[0]
    results = collection.query(query_embeddings=[q_emb], n_results=3)
    context = "\n".join(results["documents"][0])

    prompt = f"""
    You are a helpful campus assistant. Answer ONLY from the given context.

    Context:
    {context}

    Question: {question}
    Answer:
    """

    return llm.generate(prompt, max_tokens=200)

user_input = st.text_input("Ask a question about rules, attendance, hostel, library etc.")

if user_input:
    with st.spinner("Thinking..."):
        reply = answer_question(user_input)
    st.write("**Answer:**")
    st.info(reply)
