from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer
from gpt4all import GPT4All

# -------- KNOWLEDGE BASE ----------
def load_pdf_text(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        txt = page.extract_text()
        if txt:
            text += txt + "\n"
    return text

pdf_paths = [
    "Academic-Regulations.pdf",
    "Codeofconduct.pdf",
    "library-policy-2024.pdf",
    "Student-Code-of-Conduct.pdf"
]

all_text = ""

for p in pdf_paths:
    try:
        all_text += load_pdf_text(p)
    except Exception as e:
        print("Error reading", p, e)

print("PDF text extracted!")

# split into chunks
raw_chunks = all_text.split("\n")
chunks = [c.strip() for c in raw_chunks if len(c.strip()) > 50]


# -------- VECTOR DB SETUP ----------
print("Loading embedding model...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

chroma_client = chromadb.Client()
collection = chroma_client.create_collection("campus_bot")

chunks = [c.strip() for c in all_text.split("\n") if c.strip() != ""]
embeddings = embed_model.encode(chunks)

for i, chunk in enumerate(chunks):
    collection.add(
        ids=[str(i)],
        documents=[chunk],
        embeddings=[embeddings[i]]
    )

print("Vector database ready.")

# -------- LOAD LOCAL LLM ----------
print("Loading local LLM... first time will download model...")
llm = GPT4All("mistral-7b-instruct-v0.1.Q4_0.gguf")



# -------- RAG PIPELINE ----------
def campus_assistant(question):
    # retrieve relevant info
    q_embed = embed_model.encode([question])[0]
    
    results = collection.query(
        query_embeddings=[q_embed],
        n_results=3
    )

    context = "\n".join(results["documents"][0])

    prompt = f"""
You are a campus assistant. Answer clearly and briefly.
Use only the information in the context.

Context:
{context}

Question: {question}
Answer:
"""

    answer = llm.generate(prompt, max_tokens=200)
    return answer


# -------- CHAT LOOP ----------
print("\nCampus Assistant Ready! Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break
    
    response = campus_assistant(user_input)
    print("Bot:", response)
