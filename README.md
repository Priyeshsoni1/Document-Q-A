# Document Q&A: RAG over PDFs with page citations

Ask questions about a set of PDF documents and get answers with the document and page they came from. If the documents don't contain the answer, it says so.

**Live app:** [Document Q&A on Render](https://https-document-q-a-uqh9-onrender-com.onrender.com/). The demo is loaded with documents about my own work, so you can ask it about me. It runs on free hosting, so the first load can take a minute or two.

**Stack:** Python, FastAPI, LangChain, Pinecone, OpenAI embeddings, RAGAS, Streamlit, Docker

## How it works

```mermaid
flowchart LR
  P[PDFs] --> X[Extract text per page<br/>PyMuPDF]
  X --> C[Split into chunks]
  C --> E[Embed and store<br/>in Pinecone]
  Q[Question + chat history] --> S[Search top K<br/>above a similarity threshold]
  E --> S
  S --> A[Answer with document<br/>and page citations]
```

- **Page-aware chunks** keep the page number, so each citation can be checked.
- **Follow-up questions** work, because each session keeps its history.
- **Similarity threshold** and metadata filters keep weak matches out of the answer.
- **Evaluation** with RAGAS: faithfulness, answer relevancy, context precision and context recall.
- **Monitoring** of latency, tokens and estimated cost for each request.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /api/v1/chat` | Ask a question in a session |
| `POST /api/v1/search` | Search the documents only |
| `DELETE /api/v1/chat/{session_id}` | Clear a session |
| `GET /api/v1/health` | Health check |

## Run it locally

```bash
pip install -r requirements.txt
python scripts/index_documents.py        # put your PDFs in data/documents first
uvicorn app.main:app --reload            # API on http://localhost:8000/docs
streamlit run app/ui/streamlit_app.py    # UI on http://localhost:8501
```

Or run both with `docker compose up --build`.

The `.env` file needs `OPENAI_API_KEY`, `PINECONE_API_KEY` and `PINECONE_INDEX_NAME`.

## Evaluation

```bash
python app/evaluation/evaluate_rag.py
```
