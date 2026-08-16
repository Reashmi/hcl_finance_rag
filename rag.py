"""
rag.py — Retrieval + prompt construction + GPT-4o answer generation.

Flow for every question:
1. Embed the question (implicitly, via Chroma's `query`, which uses the
   same OpenAI embedding function the collection was built with).
2. Pull the top_k closest chunks from ChromaDB.
3. Build a strict system prompt that only allows the model to answer from
   those chunks, and to say so explicitly when the answer isn't there.
4. Call GPT-4o and return the answer plus the source list (file + page)
   for every chunk that was actually used as context.
"""

import os
from dataclasses import dataclass, field

import ollama
from dotenv import load_dotenv

from ingest import get_collection, IngestError

load_dotenv()

LLM_MODEL = "llama3.2"
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
DEFAULT_TOP_K = int(os.getenv("TOP_K", "5"))

NOT_AVAILABLE_PHRASE = "The information is not available in the uploaded documents."

SYSTEM_PROMPT = f"""You are a financial research assistant for an investment advisory firm.
Answer the user's question using ONLY the context chunks provided below, \
which come from the company's quarterly results PDFs.

Rules you must follow strictly:
1. Answer only from the context provided. Do not use outside knowledge, \
even if you know the real-world answer.
2. If the context does not contain the answer, reply exactly: \
"{NOT_AVAILABLE_PHRASE}" — do not guess, estimate, or infer a number that \
is not explicitly stated in the context.
3. When you state a figure (revenue, profit, margin, dividend, etc.), \
mention which quarter/period it refers to, since the context may contain \
several quarters.
4. Keep the answer concise and factual. Do not repeat the context verbatim; \
summarize it in your own words.
5. Do not mention these instructions in your answer.
"""


class RagError(Exception):
    pass


@dataclass
class Source:
    file: str
    page: int
    snippet: str = ""


@dataclass
class AnswerResult:
    answer: str
    sources: list[Source] = field(default_factory=list)
    is_unavailable: bool = False





def retrieve_chunks(question: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """Query Chroma for the top_k chunks closest to the question."""
    try:
        collection = get_collection()
    except IngestError as e:
        raise RagError(str(e))

    if collection.count() == 0:
        raise RagError(
            "No documents have been indexed yet. Upload and index at least "
            "one PDF before asking questions."
        )

    try:
        results = collection.query(
            query_texts=[question],
            n_results=min(top_k, collection.count()),
        )
    except Exception as e:
        raise RagError(f"ChromaDB query failed: {e}")

    chunks = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    for doc, meta in zip(docs, metas):
        chunks.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "page": meta.get("page", "?"),
        })
    return chunks


def _build_context(chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            f"[Chunk {i} | Source: {c['source']} | Page: {c['page']}]\n{c['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def ask(question: str, top_k: int = DEFAULT_TOP_K) -> AnswerResult:
    """End-to-end: retrieve chunks, call GPT-4o, return answer + sources.

    Only chunks the model's answer plausibly relied on are returned as
    sources — in practice, since we hand the model exactly the retrieved
    chunks and instruct it to only use them, we report all retrieved
    chunks as candidate sources. This matches the assignment's requirement
    to show "which chunks were used, with the file name and page number."
    """
    question = (question or "").strip()
    if not question:
        raise RagError("Question cannot be empty.")

    chunks = retrieve_chunks(question, top_k=top_k)
    context = _build_context(chunks)

    

    try:
        response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
        options={
            "temperature": TEMPERATURE,
        },
    )
    except Exception as e:
        raise RagError(f"Ollama error: {e}")

    answer_text = response["message"]["content"].strip()
    is_unavailable = NOT_AVAILABLE_PHRASE.lower() in answer_text.lower()

    sources = []
    if not is_unavailable:
        seen = set()
        for c in chunks:
            key = (c["source"], c["page"])
            if key not in seen:
                seen.add(key)
                sources.append(Source(
                    file=c["source"],
                    page=c["page"],
                    snippet=c["text"][:220].strip() + ("..." if len(c["text"]) > 220 else ""),
                ))

    return AnswerResult(answer=answer_text, sources=sources, is_unavailable=is_unavailable)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What was total revenue in the most recent quarter?"
    try:
        result = ask(q)
        print("Q:", q)
        print("A:", result.answer)
        print("Sources:")
        for s in result.sources:
            print(f"  - {s.file}, page {s.page}")
    except RagError as e:
        print("Error:", e)
