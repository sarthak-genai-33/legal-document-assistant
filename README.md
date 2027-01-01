# Legal Document Assistant

Upload a contract, ask a question, and get an answer with the passages it came from.
If the document does not contain the answer, the assistant says so instead of guessing.

## How it works

```
question -> check -> retrieve -> answer -> verify citations -> response
              |          |          ^             |
           blocked   not found      +--- retry ---+--> not found
```

- **Agent:** a LangGraph workflow with conditional routing and one retry.
- **Retrieval:** BM25 by default. `LegalRAG` also accepts a LangChain embeddings object for vector search.
- **Citation check:** an answer is returned only if it cites passages that were actually retrieved.
- **Guardrails:** blocks questions that contain card, Aadhaar, PAN or US Social Security numbers, and requests to predict a case.
- **API:** FastAPI, for PDF, DOCX and TXT files up to 5 MB.

## Run it

Python 3.13 is the tested version.

```bash
pip install -r requirements-dev.txt
uvicorn app:app --reload
```

```bash
curl -F "file=@data/sample_docs/employment_agreement.txt" localhost:8000/documents
curl -H "Content-Type: application/json" \
  -d '{"question": "How many days of paid leave are there?"}' localhost:8000/ask
```

API docs are at `http://localhost:8000/docs`.

No API key is needed. In this offline mode the assistant quotes the best matching passage.
To have an OpenAI model write the answers, copy `.env.example` to `.env` and set `OPENAI_API_KEY`.

## Tests and evaluation

```bash
pytest
python -m evaluation.legal_eval
```

Offline results on the 12 questions in `data/eval_cases.json`:

| Measure | Result |
|---|---|
| Right clause in the top 3 passages | 9 of 9 |
| Right answer | 8 of 9 |
| Refused when the answer is not in the document | 3 of 3 |

This is a small set on one fictional contract, so it catches regressions rather than proving accuracy.
The miss is a question about notice during probation, where the general notice clause ranks first.

## Limits

- Documents are held in memory and shared by everyone using the server. There is no login.
- Scanned PDFs need OCR first.
- BM25 matches words, so it can miss a question phrased very differently from the document.
- This gives general information, not legal advice.
