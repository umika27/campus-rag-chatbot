# 📌 Campus RAG Chatbot

An AI chatbot that answers student queries about **attendance rules,
exams, hostel policies, and library guidelines** using official
institute documents.

This project uses **Retrieval-Augmented Generation (RAG)** to search PDF
rulebooks and generate accurate answers --- **fully offline and without
API keys**.

## 🚀 Features

-   ✔️ Answers questions from official campus PDFs\
-   ✔️ Works **locally** without internet or API usage\
-   ✔️ Simple Streamlit web UI\
-   ✔️ Uses RAG pipeline (Retrieval + LLM Generation)\
-   ✔️ Custom college documents as knowledge base

## 🧠 How it works

1.  Extracts text from uploaded PDF documents\
2.  Breaks text into manageable chunks\
3.  Converts chunks to embeddings using **Sentence Transformers**\
4.  Stores embeddings in **ChromaDB**\
5.  Retrieves the most relevant chunks for a user question\
6.  Local LLM (GPT4All) uses retrieved context to answer

## 🛠️ Tech Stack

-   Python\
-   Streamlit\
-   GPT4All (offline LLM)\
-   ChromaDB\
-   Sentence Transformers\
-   PyPDF

## 📂 Documents used

-   Academic Regulations\
-   Student Code of Conduct\
-   Hostel Rules\
-   Library Policy

> You can replace these PDFs with your own institute documents.

## ▶️ Running the chatbot (console mode)

    python app.py

## 💬 Running the web UI

    streamlit run ui.py

## 🧪 Example questions to try

-   What is the minimum attendance required?\
-   What is the penalty for smoking?\
-   What are library opening hours?\
-   What happens if I miss hostel curfew?\
-   What is FFCS?

## ⭐ Future Improvements

-   Deploy with Hugging Face Spaces\
-   Add chat history\
-   Add source citation references\
-   Add OCR for scanned PDFs

## Author
**Umika Sood**
