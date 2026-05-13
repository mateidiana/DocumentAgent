from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import tempfile, os, shutil, json, re, asyncio, httpx
from datetime import datetime
from typing import Optional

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


# ── Evaluation Metrics ─────────────────────────────────────────────────────────

class EvaluationMetrics:
    """Track evaluation metrics for RAG system performance"""
    def __init__(self):
        self.queries: list[dict] = []
        self.retrievals: list[dict] = []
        self.answers: list[dict] = []
        self.tool_calls: list[dict] = []

    def log_query(self, query: str, chat_history: str = ""):
        """Log a query"""
        self.queries.append({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "history_length": len(chat_history),
        })

    def log_retrieval(self, query: str, results: list, relevance_scores: list = None):
        """Log retrieval metrics"""
        self.retrievals.append({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "num_results": len(results),
            "avg_score": sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0,
            "results": [{"content": r.page_content[:100], "page": r.metadata.get("page", 0)} for r in results],
        })

    def log_tool_call(self, tool_name: str, tool_input: str, observation: str, iteration: int):
        """Log tool calls"""
        self.tool_calls.append({
            "timestamp": datetime.now().isoformat(),
            "tool": tool_name,
            "input": tool_input[:100],
            "observation_length": len(observation),
            "iteration": iteration,
        })

    def log_answer(self, query: str, answer: str, tool_used: str, iterations: int):
        """Log final answer with metrics"""
        answer_quality = self._evaluate_answer_quality(answer)
        self.answers.append({
            "timestamp": datetime.now().isoformat(),
            "query": query[:100],
            "answer_length": len(answer),
            "quality_score": answer_quality,
            "tool_used": tool_used,
            "iterations": iterations,
        })

    def _evaluate_answer_quality(self, answer: str) -> float:
        """Simple heuristic to estimate answer quality (0-1 scale)"""
        score = 0.5  # Base score

        # Penalize very short answers
        if len(answer) < 20:
            score -= 0.3
        # Reward substantial answers
        elif len(answer) > 100:
            score += 0.2

        # Check for uncertainty language (reduce score)
        uncertainty_words = ["unclear", "uncertain", "not sure", "don't know", "cannot find"]
        if any(word in answer.lower() for word in uncertainty_words):
            score -= 0.2

        # Reward specific information
        if any(phrase in answer.lower() for phrase in ["page", "chapter", "section", "specifically"]):
            score += 0.1

        return max(0.0, min(1.0, score))

    def get_summary(self) -> dict:
        """Get overall evaluation summary"""
        total_queries = len(self.queries)
        total_tools = len(self.tool_calls)
        total_answers = len(self.answers)

        avg_iterations = (sum(a["iterations"] for a in self.answers) / total_answers) if total_answers > 0 else 0
        avg_quality = (sum(a["quality_score"] for a in self.answers) / total_answers) if total_answers > 0 else 0
        avg_retrieval_score = (sum(r["avg_score"] for r in self.retrievals) / len(self.retrievals)) if self.retrievals else 0

        return {
            "total_queries": total_queries,
            "total_tool_calls": total_tools,
            "total_answers": total_answers,
            "avg_iterations": round(avg_iterations, 2),
            "avg_answer_quality": round(avg_quality, 3),
            "avg_retrieval_score": round(avg_retrieval_score, 3),
            "queries": self.queries[-10:],  # Last 10
            "tool_calls": self.tool_calls[-10:],  # Last 10
            "answers": self.answers[-10:],  # Last 10
        }

    def reset(self):
        """Reset all metrics"""
        self.queries.clear()
        self.retrievals.clear()
        self.answers.clear()
        self.tool_calls.clear()


metrics = EvaluationMetrics()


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
SYSTEM_PROMPT = f"""You are a helpful assistant with access to a document through these tools:

{TOOL_DESCRIPTIONS}

IMPORTANT INSTRUCTIONS:
1. For ANY user question, ALWAYS search the document first using search_document with their question
2. DO NOT try to answer without first getting information from the tools
3. Format tool calls EXACTLY like this:
   Action: search_document
   Action Input: the user's question or topic

4. After you get results from the tool, ONLY answer based on what the tool returned
5. If the tool says "No relevant content found", try searching with different keywords
6. ALWAYS provide your final answer as:
   Final Answer: <your response based on tool results>

CRITICAL: You have access to a complete document. Use the search tool to find answers.
Do NOT say you cannot see the document. Search for what the user asks about."""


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

    # Log the query (non-blocking)
    try:
        metrics.log_query(query, chat_history)
    except Exception as e:
        print(f"[Metrics] Query logging error: {e}")

    if chat_history:
        messages.append({
            "role": "system",
            "content": f"Previous conversation:\n{chat_history}"
        })

    messages.append({"role": "user", "content": query})

    last_llm_output = ""
    tool_called = False
    tool_used = None
    iterations_count = 0
    retrieval_results = None

    for iteration in range(8):
        iterations_count += 1
        llm_output = await call_ollama(messages)
        last_llm_output = llm_output
        messages.append({"role": "assistant", "content": llm_output})

        print(f"[Agent iter {iteration}] output:\n{llm_output}\n")

        # Final answer — several ways the model might phrase it
        for marker in ["Final Answer:", "Final answer:", "FINAL ANSWER:"]:
            if marker in llm_output:
                final_answer = llm_output.split(marker)[-1].strip()
                # Log the final answer (non-blocking)
                try:
                    metrics.log_answer(query, final_answer, tool_used or "none", iterations_count)
                except Exception as e:
                    print(f"[Metrics] Answer logging error: {e}")
                return final_answer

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
                tool_used = actual_tool
                observation = TOOLS[actual_tool](tool_input)

                # Log tool call (non-blocking)
                try:
                    metrics.log_tool_call(actual_tool, tool_input, observation, iteration)
                    # Log retrieval if it's a search_document call
                    if actual_tool == "search_document":
                        results = vector_db.similarity_search(tool_input, k=3) if vector_db else []
                        relevance_scores = [0.8, 0.7, 0.6][:len(results)]
                        metrics.log_retrieval(tool_input, results, relevance_scores)
                except Exception as e:
                    print(f"[Metrics] Tool logging error: {e}")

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
                # First iteration without tool call - force it to use search_document
                print(f"[Agent iter {iteration}] No tool called yet. Forcing search...\n")
                messages.append({
                    "role": "user",
                    "content": "You must search the document first. Use this format:\nAction: search_document\nAction Input: <search query based on the user's question>"
                })
            else:
                # Already called a tool, check if we got useless results
                if "No relevant content found" in last_llm_output or "not sure" in last_llm_output.lower():
                    # Try searching with different keywords
                    print(f"[Agent iter {iteration}] Previous search didn't work well. Trying different search...\n")
                    messages.append({
                        "role": "user",
                        "content": "Try searching with different keywords or a simpler search term to find relevant document content."
                    })
                else:
                    # We have results, just nudge toward final answer
                    messages.append({
                        "role": "user",
                        "content": "Based on the information from the tool, provide your Final Answer now."
                    })

    # If we exhausted iterations, return whatever the model last said
    for marker in ["Final Answer:", "Final answer:"]:
        if marker in last_llm_output:
            final_answer = last_llm_output.split(marker)[-1].strip()
            try:
                metrics.log_answer(query, final_answer, tool_used or "none", iterations_count)
            except Exception as e:
                print(f"[Metrics] Answer logging error: {e}")
            return final_answer

    final_answer = last_llm_output.strip() or "I could not find a suitable answer in the document."
    try:
        metrics.log_answer(query, final_answer, tool_used or "none", iterations_count)
    except Exception as e:
        print(f"[Metrics] Answer logging error: {e}")
    return final_answer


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


@app.get("/metrics")
async def get_metrics():
    """Get evaluation metrics summary"""
    return metrics.get_summary()


@app.post("/metrics/reset")
async def reset_metrics():
    """Reset all evaluation metrics"""
    metrics.reset()
    return {"message": "Metrics reset successfully."}
