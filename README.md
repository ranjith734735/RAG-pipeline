# DocuMind AI — Local RAG Document Assistant

A Retrieval-Augmented Generation (RAG) question-answering app. Upload your own documents, index their contents with Ollama embeddings, and ask questions grounded in the uploaded material.

## Features

- Upload PDF, DOCX, TXT, Markdown, and CSV files.
- Extract and chunk document text with source metadata.
- Create local vector embeddings using `nomic-embed-text`.
- Retrieve relevant passages with cosine similarity.
- Generate answers with a local Ollama chat model (default: `llama3.2`).
- Show source file, page/row information, and similarity scores.
- No hosted API key required. Your documents and models stay on your machine.

## 1. Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running

Pull the two models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

If Ollama is not already running as a background service, start it in a separate terminal:

```bash
ollama serve
```

## 2. Install

```bash
git clone https://github.com/ranjith734735/RAG-pipeline.git
cd RAG-pipeline
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Run

```bash
streamlit run app.py
```

Upload documents in the sidebar, click **Build knowledge base**, then ask questions in the chat.

## Configuration

Optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `OLLAMA_CHAT_MODEL` | `llama3.2` | Answer generation model |
| `TOP_K` | `4` | Number of passages retrieved |

## How it works

1. **Load** — extract text from uploaded files.
2. **Chunk** — split long text into overlapping passages.
3. **Embed** — Ollama converts passages into vectors.
4. **Retrieve** — compare the question vector with stored vectors using cosine similarity.
5. **Generate** — send the best passages to the local chat model with grounded-answer instructions.
6. **Cite** — display the source passages used to form the answer.

## Notes

- This is a local, in-memory prototype. The knowledge base is rebuilt when the app session is reset or the page is refreshed.
- Answers depend on document quality and retrieval. Verify important information against the source.
- Scanned/image-only PDFs need OCR before indexing; OCR is not included yet.
