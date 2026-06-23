"""
A minimal Retrieval-Augmented Generation (RAG) pipeline.

Flow:
  1. Load .txt documents from the documents/ folder
  2. Split them into overlapping chunks
  3. Embed the chunks and store them in a Chroma vector database
  4. For a user question, retrieve the most relevant chunks
  5. Send the chunks + question to Claude and print a grounded answer
"""

import os
import glob
from dotenv import load_dotenv
import chromadb
from anthropic import Anthropic

# Load the API key from .env into the environment
load_dotenv()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# ----- Configuration -----
DOCS_PATH = "documents/*.txt"
CHUNK_SIZE = 800        # was 500 — bigger chunks keep related info together
CHUNK_OVERLAP = 100     # was 50 — more overlap preserves context across boundaries
TOP_K = 4               # was 3 — retrieve a bit more context
MODEL = "claude-sonnet-4-5"


def load_documents():
    """Read every .txt file in documents/ and return a list of (filename, text)."""
    docs = []
    for path in glob.glob(DOCS_PATH):
        with open(path, "r", encoding="utf-8") as f:
            docs.append((os.path.basename(path), f.read()))
    return docs


def chunk_text(text):
    """Split text into overlapping chunks for better retrieval precision."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def build_vector_store():
    """Load docs, chunk them, and store them in an in-memory Chroma collection."""
    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(name="knowledge_base")

    chunk_id = 0
    for filename, text in load_documents():
        for chunk in chunk_text(text):
            collection.add(
                documents=[chunk],
                ids=[f"chunk_{chunk_id}"],
                metadatas=[{"source": filename}],
            )
            chunk_id += 1

    print(f"Indexed {chunk_id} chunks into the vector store.\n")
    return collection


def retrieve(collection, question):
    """Return the most relevant chunks for the question."""
    results = collection.query(query_texts=[question], n_results=TOP_K)
    return results["documents"][0], results["metadatas"][0]


def answer_question(collection, question):
    """Retrieve context and ask Claude to answer using only that context."""
    chunks, sources = retrieve(collection, question)
    context = "\n\n".join(chunks)

    prompt = (
        "Answer the question using ONLY the context below. "
        "If the context does not contain the answer, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    response = client.messages.create(
        model=MODEL,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )

    answer = response.content[0].text
    used_sources = ", ".join(sorted(set(m["source"] for m in sources)))
    return answer, used_sources


def main():
    print("Building knowledge base...")
    collection = build_vector_store()
    print("Ask a question about RAG or vector search. Type 'quit' to exit.\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        answer, sources = answer_question(collection, question)
        print(f"\nAnswer:\n{answer}")
        print(f"\n(Sources: {sources})\n")


if __name__ == "__main__":
    main()