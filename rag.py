from pathlib import Path
import re
import numpy as np
import fitz
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
from google import genai

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-2.5-flash"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

@st.cache_resource
def get_embedder():
    return SentenceTransformer(EMBED_MODEL)

def get_gemini_client():
    api_key = st.secrets.get("GEMINI_API_KEY", None)
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to Streamlit Secrets.")
    return genai.Client(api_key=api_key)

def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def extract_pdf_pages(pdf_path):
    pages = []
    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            for chunk in split_text(text):
                pages.append({
                    "text": chunk,
                    "source": pdf_path.name,
                    "page": page_number
                })
    return pages

def build_vector_store(pdf_dir):
    pdf_dir = Path(pdf_dir)
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise RuntimeError("No PDF files found. Add at least one .pdf file to the PDF/ folder.")

    chunks = []
    for pdf_path in pdf_files:
        chunks.extend(extract_pdf_pages(pdf_path))
    if not chunks:
        raise RuntimeError("No text could be extracted from the PDFs. Scanned PDFs need OCR.")

    embedder = get_embedder()
    texts = [item["text"] for item in chunks]
    vectors = embedder.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return {"index": index, "chunks": chunks, "files": [p.name for p in pdf_files]}

def retrieve(question, store, top_k=4):
    embedder = get_embedder()
    query_vector = embedder.encode(
        [question], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, indices = store["index"].search(query_vector, min(top_k, len(store["chunks"])))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        item = dict(store["chunks"][int(idx)])
        item["score"] = float(score)
        results.append(item)
    return results

def generate_answer(question, retrieved_chunks):
    if not retrieved_chunks:
        return "I could not find relevant information in the provided documents."

    context = "\n\n".join(
        f"[Source: {item['source']}, Page: {item['page']}]\n{item['text']}"
        for item in retrieved_chunks
    )
    prompt = f"""You are a document-grounded question answering assistant.
Answer the user's question using ONLY the supplied context.
If the context does not contain the answer, clearly say that the provided documents do not specify it.
Do not use outside knowledge or invent facts.
Cite supporting information inline using [filename, page number].

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

    response = get_gemini_client().models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )
    return (response.text or "").strip()

def answer_question(question, store, top_k=4):
    sources = retrieve(question, store, top_k)
    answer = generate_answer(question, sources)
    return {"answer": answer, "sources": sources}
