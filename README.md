 Finance RAG – Financial Research Assistant

A Retrieval-Augmented Generation (RAG) application for asking questions about financial quarterly-result PDFs.

The application allows users to upload financial reports, extract and chunk their text, generate local embeddings using Ollama, store those embeddings in ChromaDB, and ask questions using a local Llama 3.2 model.

 1. Project Overview

This project implements a financial document question-answering system using Retrieval-Augmented Generation (RAG).

Users can:

- Upload quarterly financial-result PDF files.
- Extract text from the PDFs.
- Split the extracted text into smaller chunks.
- Generate embeddings locally using Ollama `nomic-embed-text`.
- Store the chunks and embeddings in persistent ChromaDB storage.
- Ask questions about the uploaded financial documents.
- Retrieve the most relevant document chunks.
- Generate an answer using Ollama `llama3.2`.
- Display the source PDF filename and page number for the retrieved information.

The application is designed to answer questions using the uploaded documents rather than relying on outside knowledge.

 2. RAG Architecture / Flow

The complete application flow is:


                USER
                  |
                  v
           Upload Financial PDF
                  |
                  v
          PDF Text Extraction
             (pdfplumber)
                  |
                  v
            Text Chunking
   RecursiveCharacterTextSplitter
       chunk size = 1000
       overlap = 150
                  |
                  v
       Ollama Embedding Model
          nomic-embed-text
                  |
                  v
       768-dimensional vectors
                  |
                  v
             ChromaDB
       Persistent Vector Store
                  |
                  |
        User asks a question
                  |
                  v
       Question is embedded
          using Ollama
                  |
                  v
       ChromaDB similarity search
                  |
                  v
          Top-K relevant chunks
                  |
                  v
       Context + Question
                  |
                  v
          Ollama llama3.2
                  |
                  v
             Final Answer
                  |
                  v
       Source PDF + Page Number



Project Structure


finance-rag/
│
├── app.py
├── ingest.py
├── rag.py
├── requirements.txt
├── README.md
│
├── data/
│   └── uploaded PDF files
│
└── chroma_db/
    └── persistent ChromaDB data


