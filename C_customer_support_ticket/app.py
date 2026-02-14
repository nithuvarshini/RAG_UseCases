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
class Ticket:
    id: str
    text: str
    source: str = ""

# -----------------------------------------------
# LOAD CLOSED TICKETS
# -----------------------------------------------
def load_tickets(filepath: str) -> List[Ticket]:
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    blocks = [b.strip() for b in content.split("\n\n") if len(b.strip()) > 20]
    tickets = [Ticket(id=f"ticket_{i}", text=b, source="closed_tickets.txt") for i, b in enumerate(blocks)]
    return tickets

# -----------------------------------------------
# SIMPLE TF-IDF RAG RETRIEVER
# -----------------------------------------------
class TicketRAG:
    def __init__(self, tickets: List[Ticket]):
        self.tickets = tickets
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([t.text for t in tickets])

    def retrieve(self, query: str, top_k: int = 3):
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        idx = np.argsort(sims)[::-1][:top_k]
        # Return tickets even if sim = 0
        return [(self.tickets[i], float(sims[i])) for i in idx]

# -----------------------------------------------
# ASK PHI3 TO SUGGEST RESOLUTION
# -----------------------------------------------
def ask_phi3(context: str, ticket_issue: str) -> str:
    prompt = f"""
You are a support assistant.

Given past resolved tickets, suggest a response to a new customer issue.
Use the context below to suggest a resolution.
You may use your reasoning to adapt the response to the new issue.


Context:
{context}

Customer Issue:
{ticket_issue}

Suggested Resolution:
"""
    try:
        response = ollama.chat(model="phi3:latest", messages=[{"role": "user", "content": prompt}])
        print("\n--- DEBUG: Raw Ollama Response ---")
        print(response)
        return response["message"]["content"]
    except Exception as e:
        print("\n--- DEBUG: Ollama Error ---")
        print(e)
        return "Error talking to Ollama"

# -----------------------------------------------
# INIT FLASK
# -----------------------------------------------
app = Flask(__name__)

tickets = load_tickets("closed_tickets.txt")
rag = TicketRAG(tickets)

@app.route("/")
def home():
    return render_template("index.html", model="phi3:latest")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    messages = data.get("messages", [])
    user_message = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            user_message = m.get("content")
            break

    if not user_message:
        return jsonify({"reply": "No message received."})

    results = rag.retrieve(user_message)
    print("\n--- DEBUG: Retrieved Documents ---")
    for doc, sim in results:
        print(f"ID: {doc.id} | SIM: {sim:.4f}\nText: {doc.text[:200]}...\n")  # show first 200 chars

    if not results:
        return jsonify({"reply": "No matching context found."})


    context = "\n\n".join([f"[{doc.id}] {doc.text}" for doc, _ in results])
    print("\n--- DEBUG: Context Sent to Ollama ---")
    print(context[:500] + "...")  # only first 500 chars
    reply = ask_phi3(context, user_message)
    return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(debug=True)
