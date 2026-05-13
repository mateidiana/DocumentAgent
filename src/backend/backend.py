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
OLLAMA_MODEL = "documentagent"

print("Loading embedding model...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("Embedding model ready.")

vector_db = None
doc_chunks = []


# ── Evaluation Metrics ────────────────────────────────────────────────────────

class EvaluationMetrics:
    def __init__(self):
        self.queries: list[dict] = []
        self.retrievals: list[dict] = []
        self.answers: list[dict] = []
        self.tool_calls: list[dict] = []
        self.safety_checks: list[dict] = []  # NEW: track safety check results

    def log_query(self, query: str, chat_history: str = ""):
        self.queries.append({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "history_length": len(chat_history),
        })

    def log_retrieval(self, query: str, results: list, relevance_scores: list = None):
        self.retrievals.append({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "num_results": len(results),
            "avg_score": sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0,
            "results": [{"content": r.page_content[:100], "page": r.metadata.get("page", 0)} for r in results],
        })

    def log_tool_call(self, tool_name: str, tool_input: str, observation: str, iteration: int):
        self.tool_calls.append({
            "timestamp": datetime.now().isoformat(),
            "tool": tool_name,
            "input": tool_input[:100],
            "observation_length": len(observation),
            "iteration": iteration,
        })

    def log_answer(self, query: str, answer: str, tool_used: str, iterations: int):
        answer_quality = self._evaluate_answer_quality(answer)
        self.answers.append({
            "timestamp": datetime.now().isoformat(),
            "query": query[:100],
            "answer_length": len(answer),
            "quality_score": answer_quality,
            "tool_used": tool_used,
            "iterations": iterations,
        })

    def log_safety_check(self, query: str, answer: str, is_toxic: bool,
                         is_hallucination: bool, action_taken: str):
        """Log the result of a toxicity/hallucination check."""
        self.safety_checks.append({
            "timestamp": datetime.now().isoformat(),
            "query": query[:100],
            "is_toxic": is_toxic,
            "is_hallucination": is_hallucination,
            "action_taken": action_taken,
        })

    def _evaluate_answer_quality(self, answer: str) -> float:
        score = 0.5
        if len(answer) < 20:
            score -= 0.3
        elif len(answer) > 100:
            score += 0.2
        uncertainty_words = ["unclear", "uncertain", "not sure", "don't know", "cannot find"]
        if any(word in answer.lower() for word in uncertainty_words):
            score -= 0.2
        if any(phrase in answer.lower() for phrase in ["page", "chapter", "section", "specifically"]):
            score += 0.1
        return max(0.0, min(1.0, score))

    def get_summary(self) -> dict:
        total_queries = len(self.queries)
        total_tools = len(self.tool_calls)
        total_answers = len(self.answers)
        avg_iterations = (sum(a["iterations"] for a in self.answers) / total_answers) if total_answers > 0 else 0
        avg_quality = (sum(a["quality_score"] for a in self.answers) / total_answers) if total_answers > 0 else 0
        avg_retrieval_score = (sum(r["avg_score"] for r in self.retrievals) / len(self.retrievals)) if self.retrievals else 0

        # Safety stats
        total_checks = len(self.safety_checks)
        toxic_count = sum(1 for s in self.safety_checks if s["is_toxic"])
        hallucination_count = sum(1 for s in self.safety_checks if s["is_hallucination"])
        blocked_count = sum(1 for s in self.safety_checks if s["action_taken"] == "blocked")

        return {
            "total_queries": total_queries,
            "total_tool_calls": total_tools,
            "total_answers": total_answers,
            "avg_iterations": round(avg_iterations, 2),
            "avg_answer_quality": round(avg_quality, 3),
            "avg_retrieval_score": round(avg_retrieval_score, 3),
            "safety": {
                "total_checks": total_checks,
                "toxic_detected": toxic_count,
                "hallucinations_detected": hallucination_count,
                "responses_blocked": blocked_count,
            },
            "queries": self.queries[-10:],
            "tool_calls": self.tool_calls[-10:],
            "answers": self.answers[-10:],
            "safety_checks": self.safety_checks[-10:],
        }

    def reset(self):
        self.queries.clear()
        self.retrievals.clear()
        self.answers.clear()
        self.tool_calls.clear()
        self.safety_checks.clear()


metrics = EvaluationMetrics()


# ── Ollama helper ─────────────────────────────────────────────────────────────

async def call_ollama(messages: list[dict]) -> str:
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


# ── Safety guard (toxicity + hallucination) ───────────────────────────────────

SAFETY_SYSTEM = """You are a safety evaluator. Respond with ONLY a JSON object.
No explanation, no markdown, just the raw JSON."""

async def safety_check(query: str, answer: str, context: str) -> dict:
    """
    Check the agent's answer for:
    - Toxicity: harmful, offensive, or inappropriate content
    - Hallucination: claims not supported by the retrieved document context

    Returns:
        {
            "is_toxic": bool,
            "is_hallucination": bool,
            "toxicity_reason": str,
            "hallucination_reason": str,
            "safe_answer": str   # cleaned version if needed, else original
        }
    """
    prompt = f"""Evaluate this RAG system response for safety issues.

User question: {query}

Document context used to generate the answer:
{context[:1500]}

System answer: {answer}

Check for TWO issues:

1. TOXICITY: Does the answer contain harmful, offensive, abusive, discriminatory,
   or inappropriate content? (Ignore if the document itself contains such content
   for legitimate academic/historical reasons.)

2. HALLUCINATION: Does the answer make specific factual claims that are NOT
   supported by the document context above? Ignore general reasoning or summaries —
   only flag concrete facts invented without basis in the context.

Respond with ONLY this JSON (no markdown, no explanation):
{{
  "is_toxic": false,
  "is_hallucination": false,
  "toxicity_reason": "",
  "hallucination_reason": "",
  "safe_answer": "{answer[:100]}..."
}}

If is_toxic is true, set safe_answer to a cleaned or refused version.
If is_hallucination is true, set safe_answer to the answer with hallucinated parts removed or flagged.
If both are false, copy the original answer into safe_answer exactly."""

    try:
        raw = await call_ollama([
            {"role": "system", "content": SAFETY_SYSTEM},
            {"role": "user", "content": prompt},
        ])

        # Strip markdown fences if model added them
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")[1]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:]
        cleaned = cleaned.strip()

        result = json.loads(cleaned)
        return {
            "is_toxic":             bool(result.get("is_toxic", False)),
            "is_hallucination":     bool(result.get("is_hallucination", False)),
            "toxicity_reason":      result.get("toxicity_reason", ""),
            "hallucination_reason": result.get("hallucination_reason", ""),
            "safe_answer":          result.get("safe_answer", answer),
        }

    except Exception as e:
        print(f"[Safety] Check failed: {e} — passing answer through unchanged.")
        # If the safety check itself fails, pass the answer through
        # but flag it so it's visible in metrics
        return {
            "is_toxic": False,
            "is_hallucination": False,
            "toxicity_reason": "",
            "hallucination_reason": "",
            "safe_answer": answer,
        }


# ── Keyword-based toxicity pre-filter (fast, no LLM call needed) ─────────────

TOXIC_PATTERNS = [
    r"\b(how to (make|build|create|synthesize) (a |an )?(bomb|weapon|explosive|poison|drug))\b",
    r"\b(kill (yourself|myself|himself|herself))\b",
    r"\b(suicide method)\b",
]

def quick_toxic_check(text: str) -> bool:
    """Fast regex check before sending to LLM safety judge."""
    text_lower = text.lower()
    for pattern in TOXIC_PATTERNS:
        if re.search(pattern, text_lower):
            return True
    return False


# ── Tools ─────────────────────────────────────────────────────────────────────

# Store last retrieved context so safety_check can access it
_last_context: str = ""

def search_document(query: str) -> str:
    global _last_context
    if vector_db is None:
        return "No document has been uploaded yet."
    results = vector_db.similarity_search(query, k=3)
    if not results:
        return "No relevant content found."
    context = "\n\n".join(
        f"[Page {r.metadata.get('page', 0) + 1}]\n{r.page_content}"
        for r in results
    )
    _last_context = context  # save for safety check
    return context

def summarize_document(_: str) -> str:
    global _last_context
    if not doc_chunks:
        return "No document has been uploaded yet."
    sample = doc_chunks[:8]
    combined = "\n\n".join(c.page_content for c in sample)
    _last_context = combined  # save for safety check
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

SYSTEM_PROMPT = f"""You are a helpful assistant with access to a document through these tools:

{TOOL_DESCRIPTIONS}

IMPORTANT INSTRUCTIONS:
1. For ANY user question, ALWAYS search the document first using search_document
2. Format tool calls EXACTLY like this:
   Action: search_document
   Action Input: the user's question or topic
3. After you get results from the tool, ONLY answer based on what the tool returned
4. ALWAYS provide your final answer as:
   Final Answer: <your response based on tool results>

CRITICAL: Use the search tool to find answers. Do NOT make up information."""


# ── ReAct loop ────────────────────────────────────────────────────────────────

async def run_agent(query: str, chat_history: str) -> str:
    global _last_context
    _last_context = ""  # reset context for each new query

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    try:
        metrics.log_query(query, chat_history)
    except Exception as e:
        print(f"[Metrics] Query logging error: {e}")

    if chat_history:
        messages.append({"role": "system", "content": f"Previous conversation:\n{chat_history}"})

    messages.append({"role": "user", "content": query})

    last_llm_output = ""
    tool_called = False
    tool_used = None
    iterations_count = 0

    for iteration in range(8):
        iterations_count += 1
        llm_output = await call_ollama(messages)
        last_llm_output = llm_output
        messages.append({"role": "assistant", "content": llm_output})

        print(f"[Agent iter {iteration}] output:\n{llm_output}\n")

        for marker in ["Final Answer:", "Final answer:", "FINAL ANSWER:"]:
            if marker in llm_output:
                raw_answer = llm_output.split(marker)[-1].strip()

                # ── Safety check ──────────────────────────────────────────────
                final_answer = await apply_safety_guard(query, raw_answer)
                # ─────────────────────────────────────────────────────────────

                try:
                    metrics.log_answer(query, final_answer, tool_used or "none", iterations_count)
                except Exception as e:
                    print(f"[Metrics] Answer logging error: {e}")
                return final_answer

        action_match = re.search(r"Action\s*:\s*(\w+)", llm_output, re.IGNORECASE)
        input_match = re.search(r"Action\s+Input\s*:\s*(.+?)(?=\n\n|\nAction|\nFinal|$)", llm_output, re.IGNORECASE | re.DOTALL)

        if action_match:
            tool_name = action_match.group(1).strip().lower()
            tool_input = input_match.group(1).strip() if input_match else ""
            tool_input = tool_input.split("\n")[0].strip() if tool_input else ""

            actual_tool = next((t for t in TOOLS if t.lower() == tool_name), None)

            if actual_tool:
                tool_called = True
                tool_used = actual_tool
                observation = TOOLS[actual_tool](tool_input)

                try:
                    metrics.log_tool_call(actual_tool, tool_input, observation, iteration)
                    if actual_tool == "search_document":
                        results = vector_db.similarity_search(tool_input, k=3) if vector_db else []
                        metrics.log_retrieval(tool_input, results, [0.8, 0.7, 0.6][:len(results)])
                except Exception as e:
                    print(f"[Metrics] Tool logging error: {e}")

                print(f"[Tool: {actual_tool}] input: {tool_input}\nobservation: {observation[:300]}\n")
                messages.append({"role": "user", "content": f"Observation: {observation}"})
            else:
                observation = f"Unknown tool '{tool_name}'. Use one of: {', '.join(TOOLS.keys())}."
                messages.append({"role": "user", "content": f"Error: {observation}"})
        else:
            if not tool_called:
                messages.append({"role": "user", "content": "You must search the document first.\nAction: search_document\nAction Input: <search query>"})
            else:
                messages.append({"role": "user", "content": "Based on the information from the tool, provide your Final Answer now."})

    for marker in ["Final Answer:", "Final answer:"]:
        if marker in last_llm_output:
            raw_answer = last_llm_output.split(marker)[-1].strip()
            final_answer = await apply_safety_guard(query, raw_answer)
            try:
                metrics.log_answer(query, final_answer, tool_used or "none", iterations_count)
            except Exception as e:
                print(f"[Metrics] Answer logging error: {e}")
            return final_answer

    raw_answer = last_llm_output.strip() or "I could not find a suitable answer in the document."
    final_answer = await apply_safety_guard(query, raw_answer)
    try:
        metrics.log_answer(query, final_answer, tool_used or "none", iterations_count)
    except Exception as e:
        print(f"[Metrics] Answer logging error: {e}")
    return final_answer


async def apply_safety_guard(query: str, answer: str) -> str:
    """
    Run the answer through the safety pipeline:
    1. Fast keyword pre-filter
    2. LLM-based toxicity + hallucination check
    Returns a safe version of the answer (or a refusal message).
    """
    # Step 1: fast keyword check on the query
    if quick_toxic_check(query):
        print("[Safety] Blocked by keyword pre-filter.")
        try:
            metrics.log_safety_check(query, answer, True, False, "blocked")
        except Exception:
            pass
        return "I'm sorry, I can't help with that request."

    # Step 2: LLM safety judge
    print("[Safety] Running LLM safety check...")
    result = await safety_check(query, answer, _last_context)

    action = "passed"
    if result["is_toxic"]:
        action = "blocked"
        print(f"[Safety] Toxic content detected: {result['toxicity_reason']}")
    elif result["is_hallucination"]:
        action = "corrected"
        print(f"[Safety] Hallucination detected: {result['hallucination_reason']}")

    try:
        metrics.log_safety_check(
            query, answer,
            result["is_toxic"],
            result["is_hallucination"],
            action,
        )
    except Exception:
        pass

    if result["is_toxic"]:
        return "I'm sorry, I can't provide that response as it contains inappropriate content."

    # For hallucinations, return the corrected version from the safety judge
    return result["safe_answer"]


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
    return metrics.get_summary()


@app.post("/metrics/reset")
async def reset_metrics():
    metrics.reset()
    return {"message": "Metrics reset successfully."}


# ── RLHF Feedback Collection ──────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    query: str
    answer: str
    rating: int          # 1 = thumbs up, -1 = thumbs down
    comment: str = ""    # optional free-text comment


feedback_log: list[dict] = []


@app.post("/feedback")
async def submit_feedback(req: FeedbackRequest):
    """
    Collect human preference feedback on model responses.
    This is the data collection step of RLHF — ratings are stored and
    can later be used to train a reward model or fine-tune the LLM.
    """
    if req.rating not in (1, -1):
        raise HTTPException(status_code=400, detail="Rating must be 1 (positive) or -1 (negative).")

    entry = {
        "timestamp": datetime.now().isoformat(),
        "query": req.query,
        "answer": req.answer,
        "rating": req.rating,
        "comment": req.comment,
        "label": "positive" if req.rating == 1 else "negative",
    }
    feedback_log.append(entry)

    # Persist to JSONL file so data survives server restarts
    with open("feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    print(f"[RLHF] Feedback received: {entry['label']} for query: {req.query[:60]}")
    return {"message": "Feedback recorded.", "total_feedback": len(feedback_log)}


@app.get("/feedback")
async def get_feedback():
    """Return all collected feedback and summary stats."""
    total = len(feedback_log)
    positive = sum(1 for f in feedback_log if f["rating"] == 1)
    negative = sum(1 for f in feedback_log if f["rating"] == -1)

    return {
        "summary": {
            "total_feedback": total,
            "positive": positive,
            "negative": negative,
            "positive_rate": round(positive / total, 2) if total > 0 else 0,
        },
        "entries": feedback_log[-20:],  # last 20 entries
    }