from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import tempfile
import os
import shutil
import json
import httpx

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = None


class Message(BaseModel):
    role: str      # "user" or "assistant"
    content: str


class QueryRequest(BaseModel):
    query: str
    history: list[Message] = []
    k: int = 3


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vector_db

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        chunks = splitter.split_documents(docs)

        if vector_db is not None:
            try:
                vector_db._client.reset()
            except Exception:
                pass

        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
        )

        return {
            "message": f"Indexed {len(chunks)} chunks from {len(docs)} pages.",
            "chunks": len(chunks),
            "pages": len(docs),
        }
    finally:
        os.unlink(tmp_path)


@app.post("/query")
async def query(req: QueryRequest):
    if vector_db is None:
        raise HTTPException(status_code=400, detail="No document uploaded yet.")

    # 1. Retrieve relevant chunks for the current question
    results = vector_db.similarity_search(req.query, k=req.k)
    context = "\n\n".join(
        f"[Page {r.metadata.get('page', 0) + 1}]\n{r.page_content}"
        for r in results
    )

    # 2. Build the message list for Ollama:
    #    system prompt → previous turns → current user message (with context injected)
    system_prompt = (
        "You are a helpful assistant that answers questions based strictly on the "
        "provided document excerpts. If the answer is not contained in the excerpts, "
        "say so honestly. Do not make up information. "
        "The conversation history is provided so you can answer follow-up questions correctly."
    )

    ollama_messages = [{"role": "system", "content": system_prompt}]

    # Append previous turns as-is (no context injection needed for old turns)
    for msg in req.history:
        ollama_messages.append({"role": msg.role, "content": msg.content})

    # Inject retrieved context only into the latest user message
    user_message_with_context = (
        f"Document excerpts (retrieved for this question):\n\n{context}\n\n"
        f"---\n\nQuestion: {req.query}"
    )
    ollama_messages.append({"role": "user", "content": user_message_with_context})

    # 3. Stream response from Ollama
    async def stream_ollama():
        payload = {
            "model": OLLAMA_MODEL,
            "messages": ollama_messages,
            "stream": True,
        }
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream("POST", OLLAMA_URL, json=payload) as response:
                    if response.status_code != 200:
                        yield f"data: {json.dumps({'error': 'Ollama returned status ' + str(response.status_code)})}\n\n"
                        return
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                            token = chunk.get("message", {}).get("content", "")
                            if token:
                                yield f"data: {json.dumps({'token': token})}\n\n"
                            if chunk.get("done"):
                                yield f"data: {json.dumps({'done': True})}\n\n"
                        except json.JSONDecodeError:
                            continue
        except httpx.ConnectError:
            yield f"data: {json.dumps({'error': 'Could not connect to Ollama. Is it running? Run: ollama serve'})}\n\n"

    return StreamingResponse(stream_ollama(), media_type="text/event-stream")