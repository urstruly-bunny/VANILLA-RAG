# Vanilla RAG — Streamlit + FAISS + Gemini

A small PDF RAG app with chat and a simple evaluation page.

## 1. Add your documents and questions

- Put PDF files in `PDF/`.
- Put evaluation question blocks in `evaluation/questions.txt`.
- The parser expects blocks separated by a line of at least five hyphens.
- Each block should contain `Q`, `REFERENCE ANSWER`, `DIFFICULTY`, `ANSWERABILITY`, and `SOURCE`.

Example:

```text
Q: What is the purpose of the regulation?
REFERENCE ANSWER: [reference answer]
DIFFICULTY: Easy
ANSWERABILITY: answerable
SOURCE: V.pdf
--------------------------------------------------
```

For an unanswerable question, set `ANSWERABILITY: unanswerable` and make the reference answer explain that the source does not specify the requested information.

## 2. Run locally

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` with:

```toml
GEMINI_API_KEY = "your-real-key"
```

Then run:

```bash
streamlit run app.py
```

Never commit your real `secrets.toml` or API key.

## 3. Deploy to Streamlit Community Cloud

1. Push this project to GitHub, including the PDFs and `evaluation/questions.txt`.
2. Create a Streamlit Community Cloud app and select `app.py` as the entrypoint.
3. In the app's Advanced settings / Secrets, add:

```toml
GEMINI_API_KEY = "your-real-key"
```

4. Deploy.

## 4. Evaluation metrics

- **Source Hit@K:** whether the expected source PDF appears in the top-K retrieved chunks.
- **Source MRR:** reciprocal rank of the first retrieved chunk from the expected source PDF.
- **Correctness (1–5):** Gemini judge compares the generated answer with the reference answer.
- **Faithfulness (1–5):** Gemini judge estimates whether the answer stays grounded.
- **Answerability handling (1–5):** checks answering vs abstaining behavior.

The source retrieval metrics are document-level proxies because the questions file labels the source PDF, not exact relevant chunk IDs. Faithfulness is an LLM-judge estimate, not a formal proof. Review a sample of evaluation outputs manually.

## Notes

- This version extracts selectable text from PDFs. Scanned/image-only PDFs require OCR.
- The FAISS index is rebuilt from the PDFs when the app starts and cached while the Streamlit process is alive.
- Streamlit Community Cloud local storage is not durable. Keep source PDFs and evaluation files in GitHub; don't rely on writing the vector index to the app filesystem.
- `gemini-2.5-flash` is configured in `rag.py`. Change it there if your API account uses a different supported model.
