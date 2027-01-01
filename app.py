"""HTTP API for the legal document assistant."""

import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from agents.legal_agent import ask, build_agent
from rag.legal_rag import SUPPORTED_TYPES, LegalRAG

MAX_UPLOAD_BYTES = 5 * 1024 * 1024


class Question(BaseModel):
    question: str = Field(min_length=5, max_length=1000)


def create_app(rag: LegalRAG | None = None, llm=None) -> FastAPI:
    app = FastAPI(title="Legal Document Assistant", version="2.0.0")
    rag = rag or LegalRAG()
    agent = build_agent(rag, llm)

    @app.get("/health")
    def health():
        return {"status": "healthy", "mode": "llm" if llm else "offline"}

    @app.post("/documents", status_code=201)
    def add_document(file: UploadFile):
        name = Path(file.filename or "").name
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_TYPES:
            raise HTTPException(415, f"Use one of: {', '.join(sorted(SUPPORTED_TYPES))}")
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The file is larger than 5 MB")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"upload{suffix}"
            path.write_bytes(data)
            try:
                chunks = rag.add_file(path, source=name)
            except Exception as error:
                raise HTTPException(422, "Could not read text from this file") from error
        return {"document": name, "chunks": chunks}

    @app.post("/ask")
    def ask_question(body: Question):
        return ask(agent, body.question)

    return app


def default_llm():
    """Use OpenAI when a key is set. Otherwise run offline."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)


load_dotenv()
app = create_app(llm=default_llm())
