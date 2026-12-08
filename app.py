import streamlit as st
from pathlib import Path
from rag import build_vector_store, answer_question
from evaluation import load_questions, run_evaluation

st.set_page_config(page_title="Vanilla RAG", page_icon="📚", layout="wide")
st.title("📚 Vanilla RAG")
st.caption("PDF question answering with FAISS retrieval and Gemini")

PDF_DIR = Path("PDF")
QUESTION_FILE = Path("evaluation/questions.txt")

@st.cache_resource(show_spinner="Reading PDFs, creating embeddings, and building FAISS index...")
def get_store():
    return build_vector_store(PDF_DIR)

with st.sidebar:
    st.header("Configuration")
    top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=10, value=4)
    st.caption("The vector index is built from PDFs in the PDF/ folder and cached for this app session.")

    if st.button("Rebuild document index", use_container_width=True):
        get_store.clear()
        st.rerun()

try:
    store = get_store()
    st.success(f"Knowledge base ready: {len(store['chunks'])} chunks from {len(store['files'])} PDF(s).")
except Exception as exc:
    st.error(f"Could not build the knowledge base: {exc}")
    st.stop()

chat_tab, eval_tab, docs_tab = st.tabs(["💬 Ask questions", "📊 Evaluate RAG", "📄 Documents"])

with chat_tab:
    question = st.chat_input("Ask a question about the PDFs...")
    if question:
        with st.spinner("Retrieving context and generating an answer..."):
            result = answer_question(question, store, top_k)
        st.markdown("### Answer")
        st.write(result["answer"])
        st.markdown("### Retrieved sources")
        for i, item in enumerate(result["sources"], start=1):
            with st.expander(f"{i}. {item['source']} — page {item['page']} (score: {item['score']:.3f})"):
                st.write(item["text"])

with eval_tab:
    st.markdown("Run every question in `evaluation/questions.txt` through the same RAG pipeline.")
    st.warning("Evaluation uses Gemini as an LLM judge. This makes additional Gemini API calls.")
    if not QUESTION_FILE.exists():
        st.error("Missing evaluation/questions.txt")
    else:
        questions = load_questions(QUESTION_FILE)
        st.write(f"Loaded **{len(questions)} evaluation questions**.")
        if st.button("Run evaluation", type="primary"):
            with st.spinner("Running retrieval, answer generation, and evaluation..."):
                report = run_evaluation(questions, store, top_k)
            st.session_state["eval_report"] = report

    if "eval_report" in st.session_state:
        report = st.session_state["eval_report"]
        st.subheader("Aggregate metrics")
        metrics = report["metrics"]
        cols = st.columns(4)
        cols[0].metric("Source Hit@K", f"{metrics['source_hit_at_k']:.2f}")
        cols[1].metric("Source MRR", f"{metrics['source_mrr']:.2f}")
        cols[2].metric("Mean correctness / 5", f"{metrics['mean_correctness']:.2f}")
        cols[3].metric("Mean faithfulness / 5", f"{metrics['mean_faithfulness']:.2f}")
        st.caption("Source Hit@K and MRR are document-level proxies based on the expected SOURCE filename in questions.txt, not chunk-level gold labels.")
        st.dataframe(report["rows"], use_container_width=True)
        csv = report["dataframe"].to_csv(index=False).encode("utf-8")
        st.download_button("Download evaluation results (CSV)", csv, "rag_evaluation.csv", "text/csv")

with docs_tab:
    st.subheader("Indexed documents")
    for filename in store["files"]:
        st.write(f"📄 {filename}")
    st.caption("To add or replace PDFs, update the PDF/ folder in your GitHub repository and rebuild/restart the app.")
