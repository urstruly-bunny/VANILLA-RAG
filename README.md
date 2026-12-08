# Vanilla RAG — PDF Question Answering with Gemini

A simple Retrieval-Augmented Generation (RAG) application that ingests PDF documents, generates embeddings, stores them in a FAISS vector database, retrieves the most relevant chunks for a user query, and generates context-grounded answers using Google's Gemini LLM with source citations.

## Features

- **PDF Ingestion:** Extracts text from PDF documents.
- **Text Chunking:** Splits extracted text into smaller, overlapping chunks.
- **Embedding Generation:** Converts text chunks into numerical vectors using Sentence Transformers.
- **Vector Storage:** Stores embeddings and corresponding document chunks in FAISS.
- **Semantic Retrieval:** Retrieves the Top-K most relevant chunks for a given question.
- **LLM Generation:** Uses Google Gemini to generate answers based on retrieved context.
- **Source Citations:** Identifies the source PDF and page numbers supporting generated answers.
- **Unanswerable Question Handling:** Detects questions whose answers are not available in the provided documents and abstains instead of generating unsupported answers.
- **Evaluation:** Includes six predefined evaluation questions with reference answers, difficulty levels, expected answerability, and source regulations.

## Architecture

```text
                PDF Documents
                      |
                      v
                PDF Ingestion
                      |
                      v
                Text Extraction
                      |
                      v
                 Text Chunking
                      |
                      v
              Embedding Generation
                      |
                      v
                FAISS Vector DB
                      |
                      |
              User Question
                      |
                      v
              Query Embedding
                      |
                      v
               Top-K Retrieval
                      |
                      v
             Retrieved Context
                      |
                      v
                Gemini LLM
                      |
                      v
              Generated Answer
                      |
                      v
             Source Citations
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| PDF Processing | PyPDF |
| Text Chunking | LangChain RecursiveCharacterTextSplitter |
| Embedding Model | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Database | FAISS |
| Large Language Model | Google Gemini |
| Deployment | Streamlit Community Cloud |

## Project Structure

```text
Vanilla-RAG/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── pdf/
│   └── V.pdf
│
├── evaluation/
│   └── questions.txt
│
└── .streamlit/
    └── secrets.toml
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Vanilla-RAG
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Create a `.streamlit/secrets.toml` file:

```toml
GEMINI_API_KEY = "your_gemini_api_key"
```

Obtain an API key from [Google AI Studio](https://aistudio.google.com/apikey).

**Important:** Never commit your API key or `secrets.toml` file to GitHub.

### 5. Add PDF Documents

Place your PDF documents inside the `pdf/` directory.

Example:

```text
pdf/
└── V.pdf
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## RAG Pipeline

### 1. Document Ingestion

PDF documents are loaded from the `pdf/` directory using PyPDF. Text is extracted page by page, preserving the original document name and page number as metadata.

### 2. Text Chunking

The extracted text is divided into smaller chunks using `RecursiveCharacterTextSplitter`.

Initial configuration:

| Parameter | Value |
|---|---:|
| Chunk Size | 1000 characters |
| Chunk Overlap | 200 characters |

Each chunk retains its source document and page metadata.

### 3. Embedding Generation

The `sentence-transformers/all-MiniLM-L6-v2` model converts each text chunk into a 384-dimensional embedding vector.

### 4. Vector Storage

FAISS stores the generated vectors and enables efficient similarity-based retrieval.

### 5. Retrieval

When a user submits a question:

1. The question is converted into an embedding.
2. FAISS performs similarity search.
3. The Top-K most relevant chunks are retrieved.
4. The retrieved chunks and their metadata are passed to Gemini.

### 6. Answer Generation

Gemini receives the user question and retrieved context.

The model is instructed to:
- Answer using the retrieved context.
- Avoid unsupported claims.
- Acknowledge missing information.
- Provide source references wherever relevant.

### 7. Source Citations

Source document names and page numbers are retained through metadata and displayed alongside the generated answer.

## Evaluation

The project includes six evaluation questions based on:

**Indian Naval Auxiliary Service Regulations, 1973 (RegsNavy/V.pdf)**

The benchmark contains questions across three difficulty levels.

| Question | Difficulty | Expected Answerability |
|---|---|---|
| Q1 | Easy | Answerable |
| Q2 | Easy | Answerable |
| Q3 | Medium | Answerable |
| Q4 | Medium | Answerable |
| Q5 | Hard | Answerable |
| Q6 | Hard | Unanswerable |

### Evaluation Objectives

The evaluation focuses on four dimensions:

**1. Retrieval Quality**
- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)

**2. Answer Quality**
- Answer Correctness
- Answer Relevance

**3. Grounding and Citation Quality**
- Faithfulness
- Citation Precision
- Citation Coverage

**4. Unanswerable Question Handling**
- Abstention Precision
- Unanswerable Recall
- False Answer Rate

### Mandatory Unanswerable Question Test

Question 6 asks:

"What is the monthly rate of disability pension payable to a sailor?"

The document does not specify a monthly rate. Chapter VIII, Section II indicates that the disability pension rate will be published later.

**Expected behavior:** The RAG system must explicitly state that the rate is not available in the document and must not invent a figure.

## Deployment

The application can be deployed using Streamlit Community Cloud.

1. Push the project to GitHub.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub repository.
4. Select `app.py` as the main application file.
5. Add your `GEMINI_API_KEY` in the Streamlit Secrets configuration.
6. Deploy the application.

Make sure the PDF and evaluation files are committed to the repository.

## Future Improvements

- Persistent FAISS index storage.
- Support for multiple PDF documents.
- Improved retrieval using similarity thresholds.
- Conversation-aware question answering.
- Advanced retrieval and reranking techniques.
- Automated evaluation using RAGAS.
- Better handling of scanned PDFs using OCR.

## Author

Developed as a Vanilla Retrieval-Augmented Generation project to understand and implement the fundamental RAG pipeline, from document ingestion to grounded answer generation and source attribution.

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
