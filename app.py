from dataclasses import dataclass
from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ollama


@dataclass
class Document:
    id: str
    text: str
    source: str = ""


def load_text_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    chunks = [c.strip() for c in content.split("\n\n") if len(c.strip()) > 30]

    docs = []
    for i, chunk in enumerate(chunks):
        docs.append(
            Document(
                id=f"college_{i}",
                text=chunk,
                source=filepath
            )
        )
    return docs


class SimpleTfidfRAG:
    def __init__(self, docs: List[Document]):
        self.docs = docs
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform([d.text for d in docs])

    def retrieve(self, query, top_k=5):
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.doc_matrix).flatten()
        idx = np.argsort(sims)[::-1][:top_k]

        results = []
        for i in idx:
            if sims[i] > 0:
                results.append(self.docs[i].text)

        return results


def generate_answer(context, question):
    prompt = f"""
You are a helpful assistant.
From the context below, give  colleges  and explain briefly.


Context:
{context}

Question:
{question}
"""
    print(prompt)

    response = ollama.chat(
        model="phi3",   # change to llama3 if you want
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response["message"]["content"]


def main():
    print("=== College RAG using TF-IDF + Ollama ===")

    docs = load_text_file("colleges.txt")
    rag = SimpleTfidfRAG(docs)

    while True:
        query = input("\nAsk about college in Coimbatore (exit to quit): ")


        if query.lower() == "exit":
            print("Exiting...")
            break

        retrieved_chunks = rag.retrieve(query)

        if not retrieved_chunks:
            print("No relevant college found.")
            continue
        for i, chunk in enumerate(retrieved_chunks, start=1):
               print(f"\nChunk {i}:")
               print(chunk)
               print("-" * 40)
  

        context = "\n\n".join(retrieved_chunks)
        

        answer = generate_answer(context, query)

        print("\nAI Answer:")
        print(answer)
        print("-" * 60)


if __name__ == "__main__":
    main()
