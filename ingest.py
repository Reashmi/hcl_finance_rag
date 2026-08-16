"""
ingest.py — Load PDFs, chunk them, embed the chunks, and store them in a
persistent ChromaDB collection.

This module is deliberately self-contained: app.py just calls
`ingest_files()` and gets back a small summary dict it can display.

Design choices (documented so they can be copied into the README):
- Chunking: RecursiveCharacterTextSplitter, chunk_size=1000, overlap=150.
  Sits inside the assignment's required 800-1200 / 100-200 range. 1000 is
  large enough to usually keep a financial results table intact in one
  chunk, per the assignment's own hint about messy PDF tables.
- Every chunk keeps the source filename AND the PDF page number it came
  from, because the app must be able to cite "file, page N" for every
  answer.
- Embeddings: OpenAI text-embedding-3-small (as required).
- Vector store: ChromaDB with a PersistentClient pointed at ./chroma_db,
  so the collection survives an app restart.
"""

import os
import glob
import shutil
from pathlib import Path

import pdfplumber
import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import ollama

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "finance_reports")
EMBEDDING_MODEL = "nomic-embed-text"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


class IngestError(Exception):
    """Raised for any problem during ingestion that the UI should surface."""
    pass


def _get_openai_api_key() -> str:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise IngestError(
            "OPENAI_API_KEY is not set. Create a .env file (see .env.example) "
            "and put your key in it."
        )
    return key


def get_chroma_client() -> chromadb.PersistentClient:
    """Return a persistent Chroma client pointed at CHROMA_DIR."""
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=CHROMA_DIR)


def get_collection(client: chromadb.PersistentClient = None):
    """Get (or create) the collection, wired up with the OpenAI embedding fn.

    Using the same embedding function object at query time and at ingest
    time matters — otherwise Chroma will raise a dimension mismatch error
    if you ever swap embedding models.
    """
    if client is None:
        client = get_chroma_client()

    class OllamaEmbeddingFunction:
        def __call__(self, input):
            return [
                ollama.embeddings(
                    model="nomic-embed-text",
                    prompt=text
            )["embedding"]
            for text in input
        ]

    ollama_ef = OllamaEmbeddingFunction()

    try:
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=ollama_ef,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as e:
        raise IngestError(f"Could not open/create the ChromaDB collection: {e}")

    return collection


def extract_pages(pdf_path: str) -> list[dict]:
    """Return a list of {'page': int, 'text': str} for a single PDF.

    Pages with no extractable text (e.g. a stray blank page) are skipped,
    not stored as empty chunks.
    """
    pages = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            if len(pdf.pages) == 0:
                raise IngestError(f"{os.path.basename(pdf_path)} has no pages.")
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                text = text.strip()
                if text:
                    pages.append({"page": i, "text": text})
    except IngestError:
        raise
    except Exception as e:
        raise IngestError(f"Failed to read {os.path.basename(pdf_path)}: {e}")

    if not pages:
        raise IngestError(
            f"{os.path.basename(pdf_path)} produced no extractable text. "
            "It may be a scanned image PDF — this assignment does not "
            "require OCR, so pick a different file."
        )
    return pages


def chunk_pages(pages: list[dict], source_name: str) -> list[dict]:
    """Turn per-page text into overlapping chunks, each tagged with the
    page number it started on and the source filename.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for page in pages:
        pieces = splitter.split_text(page["text"])
        for piece in pieces:
            if piece.strip():
                chunks.append({
                    "text": piece,
                    "source": source_name,
                    "page": page["page"],
                })
    return chunks


def ingest_files(pdf_paths: list[str]) -> dict:
    """Full pipeline: read -> chunk -> embed -> store for a list of PDF
    file paths on disk. Returns a summary dict, e.g.:
        {"files": 3, "chunks": 214, "skipped": []}
    """
    if not pdf_paths:
        raise IngestError("No PDF files were provided.")

    collection = get_collection()

    total_chunks = 0
    files_ok = 0
    skipped = []

    for pdf_path in pdf_paths:
        if not os.path.exists(pdf_path):
            skipped.append({"file": pdf_path, "reason": "file not found"})
            continue

        source_name = os.path.basename(pdf_path)
        try:
            pages = extract_pages(pdf_path)
            chunks = chunk_pages(pages, source_name)
        except IngestError as e:
            skipped.append({"file": source_name, "reason": str(e)})
            continue

        if not chunks:
            skipped.append({"file": source_name, "reason": "no chunks produced"})
            continue

        ids = [f"{source_name}::p{c['page']}::{i}" for i, c in enumerate(chunks)]
        documents = [c["text"] for c in chunks]
        metadatas = [{"source": c["source"], "page": c["page"]} for c in chunks]

        try:
            # Batch in groups of 100 to stay well under API/request limits.
            batch = 100
            for start in range(0, len(documents), batch):
                collection.upsert(
                    ids=ids[start:start + batch],
                    documents=documents[start:start + batch],
                    metadatas=metadatas[start:start + batch],
                )
        except Exception as e:
            raise IngestError(f"ChromaDB error while storing '{source_name}': {e}")

        total_chunks += len(chunks)
        files_ok += 1

    if files_ok == 0:
        raise IngestError(
            "None of the provided files could be indexed. "
            f"Details: {skipped}"
        )

    return {"files": files_ok, "chunks": total_chunks, "skipped": skipped}


def ingest_directory(data_dir: str = "./data") -> dict:
    """Convenience wrapper: ingest every .pdf file found in data_dir."""
    pdf_paths = sorted(glob.glob(os.path.join(data_dir, "*.pdf")))
    if not pdf_paths:
        raise IngestError(f"No PDF files found in {data_dir}/.")
    return ingest_files(pdf_paths)


def save_uploaded_file(uploaded_file, data_dir: str = "./data") -> str:
    """Persist a Streamlit UploadedFile object to data_dir and return its
    path on disk, so ingest_files() can work with a plain path list.
    """
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    dest_path = os.path.join(data_dir, uploaded_file.name)
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(uploaded_file, f)
    return dest_path


def get_stats() -> dict:
    """Return basic stats about the current collection for the /stats
    endpoint and the Streamlit sidebar.
    """
    try:
        client = get_chroma_client()
        collection = get_collection(client)
        count = collection.count()
    except IngestError:
        raise
    except Exception as e:
        raise IngestError(f"Could not read collection stats: {e}")

    return {
        "collection_name": COLLECTION_NAME,
        "total_chunks": count,
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": os.getenv("LLM_MODEL", "gpt-4o"),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
    }


if __name__ == "__main__":
    # Lets you run `python ingest.py` from the command line to index
    # everything currently sitting in data/, without opening the UI.
    try:
        result = ingest_directory("./data")
        print(f"Indexed {result['files']} file(s), {result['chunks']} chunk(s) stored.")
        if result["skipped"]:
            print("Skipped:", result["skipped"])
    except IngestError as e:
        print(f"Ingestion failed: {e}")
