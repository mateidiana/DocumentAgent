from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import tempfile, os, shutil, json, re, asyncio, httpx

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import numexpr as ne

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"

print("Loading embedding model...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("Embedding model ready.")

vector_db = None
doc_chunks = []


# ── Tools ─────────────────────────────────────────────────────────────────────

def search_document(query: str) -> str:
    if vector_db is None:
        return "No document has been uploaded yet."
    results = vector_db.similarity_search(query, k=3)
    if not results:
        return "No relevant content found."
    return "\n\n".join(
        f"[Page {r.metadata.get('page', 0) + 1}]\n{r.page_content}"
        for r in results
    )

def summarize_document(_: str) -> str:
    if not doc_chunks:
        return "No document has been uploaded yet."
    sample = doc_chunks[:8]
    combined = "\n\n".join(c.page_content for c in sample)
    return f"Document sample ({len(doc_chunks)} chunks total):\n\n{combined}"

def calculate(expression: str) -> str:
    try:
        result = ne.evaluate(expression.strip())
        return str(result)
    except Exception as e:
        return f"Calculation error: {e}"

TOOLS = {
    "search_document": search_document,
    "summarize_document": summarize_document,
    "calculate": calculate,
}

TOOL_DESCRIPTIONS = "\n".join([
    "search_document(query) - Search for specific information in the document",
    "summarize_document(any) - Get an overview/summary of the whole document",
    "calculate(expression) - Evaluate math like '2+2' or '100*0.15'",
])

# Simpler, more permissive prompt that small models handle better
SYSTEM_PROMPT = f"""You are a helpful assistant with access to the following tools:

{TOOL_DESCRIPTIONS}

IMPORTANT: You MUST use the following format for tool calls:

Action: <tool_name>
Action Input: <input>

Then after you get the Observation from the tool, provide your answer as:

Final Answer: <your answer>

RULES:
1. Always call at least one tool first before answering
2. Use the exact format above (Action: and Action Input: on separate lines)
3. After getting the tool result (Observation), provide your Final Answer
4. Keep responses concise and helpful"""


# ── ReAct loop ────────────────────────────────────────────────────────────────

async def call_ollama(messages: list[dict]) -> str:
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


async def run_agent(query: str, chat_history: str) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if chat_history:
        messages.append({
            "role": "system",
            "content": f"Previous conversation:\n{chat_history}"
        })

    messages.append({"role": "user", "content": query})

    last_llm_output = ""
    tool_called = False

    for iteration in range(8):
        llm_output = await call_ollama(messages)
        last_llm_output = llm_output
        messages.append({"role": "assistant", "content": llm_output})

        print(f"[Agent iter {iteration}] output:\n{llm_output}\n")

        # Final answer — several ways the model might phrase it
        for marker in ["Final Answer:", "Final answer:", "FINAL ANSWER:"]:
            if marker in llm_output:
                return llm_output.split(marker)[-1].strip()

        # Parse tool call with more lenient patterns
        action_match = re.search(r"Action\s*:\s*(\w+)", llm_output, re.IGNORECASE)
        input_match = re.search(r"Action\s+Input\s*:\s*(.+?)(?=\n\n|\nAction|\nFinal|$)", llm_output, re.IGNORECASE | re.DOTALL)

        if action_match:
            tool_name = action_match.group(1).strip().lower()
            tool_input = input_match.group(1).strip() if input_match else ""

            # Clean up tool_input if it has trailing content
            tool_input = tool_input.split("\n")[0].strip() if tool_input else ""

            # Find the actual tool name (case-insensitive match)
            actual_tool = None
            for t in TOOLS.keys():
                if t.lower() == tool_name:
                    actual_tool = t
                    break

            if actual_tool:
                tool_called = True
                observation = TOOLS[actual_tool](tool_input)
                print(f"[Tool: {actual_tool}] input: {tool_input}\nobservation: {observation[:300]}\n")
                messages.append({
                    "role": "user",
                    "content": f"Observation: {observation}"
                })
            else:
                observation = f"Unknown tool '{tool_name}'. Use one of: {', '.join(TOOLS.keys())}."
                print(f"[Tool ERROR] {observation}\n")
                messages.append({
                    "role": "user",
                    "content": f"Error: {observation} Please try again with the correct tool name."
                })
        else:
            # Model didn't call a tool
            if not tool_called:
                # First iteration without tool call - force it to use a tool
                print(f"[Agent iter {iteration}] No tool called yet. Nudging model...\n")
                messages.append({
                    "role": "user",
                    "content": "You must use a tool. Please call one of the available tools (search_document or summarize_document) using the format: Action: <tool_name>\nAction Input: <input>"
                })
            else:
                # Already called a tool, just nudge toward final answer
                messages.append({
                    "role": "user",
                    "content": "Based on the information you received, please provide your Final Answer now."
                })

    # If we exhausted iterations, return whatever the model last said
    for marker in ["Final Answer:", "Final answer:"]:
        if marker in last_llm_output:
            return last_llm_output.split(marker)[-1].strip()

    return last_llm_output.strip() or "I could not find a suitable answer in the document."


# ── FastAPI models ────────────────────────────────────────────────────────────

class Message(BaseModel):
    role: str
    content: str

class QueryRequest(BaseModel):
    query: str
    history: list[Message] = []
    k: int = 3


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vector_db, doc_chunks

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        print(f"Loading PDF: {file.filename}")
        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        print(f"Loaded {len(docs)} pages")

        splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        doc_chunks = splitter.split_documents(docs)
        print(f"Created {len(doc_chunks)} chunks")

        if vector_db is not None:
            try:
                vector_db._client.reset()
            except Exception:
                pass

        print("Embedding chunks...")
        vector_db = Chroma.from_documents(
            documents=doc_chunks,
            embedding=embedding_model,
        )
        print("Indexing complete.")

        return {
            "message": f"Indexed {len(doc_chunks)} chunks from {len(docs)} pages.",
            "chunks": len(doc_chunks),
            "pages": len(docs),
        }
    except Exception as e:
        print(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


@app.post("/query")
async def query(req: QueryRequest):
    if vector_db is None:
        raise HTTPException(status_code=400, detail="No document uploaded yet.")

    chat_history = "\n".join(
        f"{m.role.capitalize()}: {m.content}" for m in req.history
    )

    async def stream():
        try:
            answer = await run_agent(req.query, chat_history)
            for char in answer:
                yield f"data: {json.dumps({'token': char})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        except httpx.ConnectError:
            yield f"data: {json.dumps({'error': 'Could not connect to Ollama. Run: ollama serve'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")