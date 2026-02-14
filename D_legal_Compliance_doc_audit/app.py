from flask import Flask, render_template, request, jsonify
from dataclasses import dataclass
from typing import List
import numpy as np
import ollama
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------------------------
# DOCUMENT CLASS
# -----------------------------------------------
@dataclass
class Document:
    id: str
    text: str
    source: str = ""

# -----------------------------------------------
# LOAD AND CHUNK LEGAL DOCUMENTS
# -----------------------------------------------
def load_text_file(filepath: str) -> List[Document]:
    """
    Reads legal/compliance documents and splits them into chunks.
    Each chunk becomes a Document object.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Split by double newlines (separate clauses or sections)
    chunks = [c.strip() for c in content.split("\n\n") if len(c.strip()) > 20]

    docs = [Document(id=f"text_chunk_{i}", text=chunk, source="legal_docs.txt")
            for i, chunk in enumerate(chunks)]
    return docs

# -----------------------------------------------
# SIMPLE TF-IDF RAG RETRIEVER
# -----------------------------------------------
class SimpleTfidfRAG:
    def __init__(self, docs: List[Document]):
        self.docs = docs
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.doc_matrix = self.vectorizer.fit_transform([d.text for d in docs])

    def retrieve(self, query: str, top_k: int = 3):
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.doc_matrix).flatten()
        idx = np.argsort(sims)[::-1][:top_k]
        return [(self.docs[i], float(sims[i])) for i in idx if sims[i] > 0]

# -----------------------------------------------
# ASK PHI3 MODEL
# -----------------------------------------------
def ask_phi3(context: str, question: str) -> str:
    prompt = f"""
You are a legal/compliance document assistant.

Answer ONLY using the context below.
Cite the section if present.
If answer is not in the context, respond: "Information not available in documentation."

Context:
{context}

Question:
{question}
"""
    response = ollama.chat(model="phi3:latest", messages=[{"role": "user", "content": prompt}])
    return response["message"]["content"]

# -----------------------------------------------
# INIT FLASK APP
# -----------------------------------------------
app = Flask(__name__)

# Load docs and initialize RAG
docs = load_text_file("legal_docs.txt")
rag = SimpleTfidfRAG(docs)

@app.route("/")
def home():
    return render_template("index.html", model="phi3:latest")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    messages = data.get("messages", [])
    user_message = ""
    # Get last user message
    for m in reversed(messages):
        if m.get("role") == "user":
            user_message = m.get("content")
            break
    if not user_message:
        return jsonify({"reply": "No message received."})

    # Retrieve relevant legal chunks
    results = rag.retrieve(user_message)

    # Debug: print what TF-IDF retrieved
    print("Retrieved Chunks for Query:", user_message)
    for doc, score in results:
        print(f"Score: {score:.4f} | Chunk ID: {doc.id}")
        print(doc.text[:200], "...")  # show first 200 chars

    if not results:
        return jsonify({"reply": "No matching context found."})

    # Combine retrieved text
    context = "\n\n".join([f"[{doc.id}] {doc.text}" for doc, _ in results])

    # Ask Phi3 for grounded answer
    reply = ask_phi3(context, user_message)
    return jsonify({"reply": reply})

# -----------------------------------------------
# ENTRY POINT
# -----------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
