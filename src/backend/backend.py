from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tempfile
import os
import shutil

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

CHROMA_DIR = "./chroma_db"
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = None


class QueryRequest(BaseModel):
    query: str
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

        if os.path.exists(CHROMA_DIR):
            shutil.rmtree(CHROMA_DIR)

        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=CHROMA_DIR,
        )
        vector_db.persist()

        return {"message": f"Indexed {len(chunks)} chunks from {len(docs)} pages."}
    finally:
        os.unlink(tmp_path)


@app.post("/query")
async def query(req: QueryRequest):
    if vector_db is None:
        raise HTTPException(status_code=400, detail="No document uploaded yet.")

    results = vector_db.similarity_search(req.query, k=req.k)
    return {
        "results": [
            {"content": r.page_content, "source": r.metadata.get("source", ""), "page": r.metadata.get("page", "")}
            for r in results
        ]
    }