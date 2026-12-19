from __future__ import annotations

import os
import streamlit as st

from src.chunker import chunk_records
from src.document_loader import load_document
from src.ollama_client import CHAT_MODEL, EMBED_MODEL, OllamaError, embed_texts, generate_answer
from src.vector_store import VectorStore

st.set_page_config(page_title="DocuMind AI", page_icon="🧠", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f7f9fc; }
.block-container { max-width: 1180px; padding-top: 2rem; }
h1, h2, h3 { font-family: 'Manrope', sans-serif; color: #17233b; }
.hero { padding: 1.5rem 1.7rem; border: 1px solid #e5eaf2; border-radius: 18px;
        background: linear-gradient(120deg,#fff,#eef5ff); margin-bottom: 1.2rem; }
.hero-kicker { color: #3867c8; font-weight: 700; font-size: .78rem; letter-spacing: .12em; }
.hero-title { color: #17233b; font-size: 2.1rem; font-weight: 800; margin: .25rem 0; }
.hero-copy { color: #60708a; margin: 0; }
[data-testid="stSidebar"] { background: #fff; border-right: 1px solid #e7ebf2; }
div[data-testid="stChatMessage"] { background: #fff; border: 1px solid #e8edf5; border-radius: 14px; }
.metric-card { background: #fff; border: 1px solid #e6ebf3; border-radius: 14px; padding: 1rem; }
.metric-label { color: #73819a; font-size: .8rem; }
.metric-value { color: #1e3154; font-size: 1.45rem; font-weight: 800; }
.stButton>button { border-radius: 10px; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

for key, default in {
    "vector_store": None,
    "chat_history": [],
    "indexed_files": [],
    "chunk_count": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

st.markdown("""
<div class="hero">
  <div class="hero-kicker">LOCAL KNOWLEDGE • PRIVATE BY DESIGN</div>
  <div class="hero-title">🧠 DocuMind AI</div>
  <p class="hero-copy">Your documents, your knowledge base. Ask questions and get answers grounded in your files.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 📚 Knowledge base")
    st.caption("Upload files to create your searchable document library.")
    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["pdf", "docx", "txt", "md", "markdown", "csv"],
        accept_multiple_files=True,
    )
    chunk_size = st.slider("Chunk size", 400, 1600, 900, 100)
    overlap = st.slider("Chunk overlap", 0, 400, 150, 25)
    top_k = st.slider("Retrieved passages", 2, 8, int(os.getenv("TOP_K", "4")))
    build_clicked = st.button("⚡ Build knowledge base", type="primary", use_container_width=True)
    if st.button("Clear knowledge base", use_container_width=True):
        st.session_state.vector_store = None
        st.session_state.chat_history = []
        st.session_state.indexed_files = []
        st.session_state.chunk_count = 0
        st.rerun()
    st.divider()
    st.markdown("### ⚙️ Local models")
    st.caption(f"Embeddings: {EMBED_MODEL}")
    st.caption(f"Chat: {CHAT_MODEL}")
    st.caption("Powered by Ollama")

if build_clicked:
    if not uploaded_files:
        st.warning("Upload at least one document before building the knowledge base.")
    else:
        records = []
        errors = []
        progress = st.progress(0, text="Reading documents...")
        for index, uploaded in enumerate(uploaded_files):
            try:
                records.extend(load_document(uploaded.name, uploaded.getvalue()))
            except Exception as exc:
                errors.append(f"{uploaded.name}: {exc}")
            progress.progress((index + 1) / (len(uploaded_files) + 1), text=f"Reading {uploaded.name}...")
        if records:
            try:
                chunks = chunk_records(records, chunk_size=chunk_size, overlap=overlap)
                progress.progress(0.75, text=f"Creating embeddings for {len(chunks)} passages...")
                vectors = embed_texts([chunk["text"] for chunk in chunks])
                st.session_state.vector_store = VectorStore(chunks, vectors)
                st.session_state.indexed_files = sorted({record["source"] for record in records})
                st.session_state.chunk_count = len(chunks)
                st.session_state.chat_history = []
                progress.progress(1.0, text="Knowledge base ready.")
                st.success(f"Indexed {len(st.session_state.indexed_files)} file(s) into {len(chunks)} passages.")
            except (OllamaError, ValueError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not build the knowledge base: {exc}")
        else:
            st.error("No readable text was found in the uploaded files.")
        for error in errors:
            st.warning(error)

store = st.session_state.vector_store
if store is None:
    st.info("👈 Upload documents and click Build knowledge base to get started.")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**1 · Upload**")
        st.caption("Add PDFs, Word files, notes, or CSV data.")
    with col2:
        st.markdown("**2 · Retrieve**")
        st.caption("Relevant passages are found using semantic similarity.")
    with col3:
        st.markdown("**3 · Ask**")
        st.caption("Get grounded answers with source references.")
else:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">FILES INDEXED</div><div class="metric-value">{len(st.session_state.indexed_files)}</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">TEXT PASSAGES</div><div class="metric-value">{st.session_state.chunk_count}</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><div class="metric-label">RETRIEVAL MODE</div><div class="metric-value">Semantic</div></div>', unsafe_allow_html=True)

    with st.expander("View indexed files"):
        for filename in st.session_state.indexed_files:
            st.write(f"📄 {filename}")

    st.markdown("### 💬 Ask your documents")
    for item in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(item["question"])
        with st.chat_message("assistant"):
            st.markdown(item["answer"])
            with st.expander("Sources used"):
                for source in item["sources"]:
                    st.markdown(
                        f"**{source['label']}** · {source['source']} · {source['location']} "
                        f"· similarity {source['score']:.3f}"
                    )
                    st.caption(source["text"])

    question = st.chat_input("Ask a question about your uploaded documents...")
    if question:
        try:
            with st.spinner("Searching your documents and generating an answer..."):
                query_vector = embed_texts([question])[0]
                results = store.search(query_vector, top_k=top_k)
                context_parts = []
                sources = []
                for index, result in enumerate(results, start=1):
                    label = f"[{index}]"
                    context_parts.append(
                        f"{label} Source: {result['source']} ({result['location']})\n{result['text']}"
                    )
                    sources.append({
                        "label": label,
                        "source": result["source"],
                        "location": result["location"],
                        "score": result["score"],
                        "text": result["text"],
                    })
                answer = generate_answer(question, "\n\n".join(context_parts))
                st.session_state.chat_history.append({
                    "question": question,
                    "answer": answer,
                    "sources": sources,
                })
            st.rerun()
        except (OllamaError, ValueError) as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Something went wrong while answering: {exc}")

st.caption("DocuMind AI · Local RAG prototype · Verify important answers against the original documents.")
