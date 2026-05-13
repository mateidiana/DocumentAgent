"""
Evaluation Demo Script
This script demonstrates how to use the evaluation metrics in the backend.
"""

import httpx
import json
import asyncio
from typing import Optional


class EvaluationClient:
    """Client to interact with the evaluation endpoints"""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url

    async def get_metrics(self) -> dict:
        """Get evaluation metrics from the backend"""
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{self.base_url}/metrics")
            response.raise_for_status()
            return response.json()

    async def reset_metrics(self) -> dict:
        """Reset evaluation metrics"""
        async with httpx.AsyncClient() as client:
            response = await client.post(f"{self.base_url}/metrics/reset")
            response.raise_for_status()
            return response.json()

    async def upload_document(self, file_path: str) -> dict:
        """Upload a PDF document"""
        with open(file_path, "rb") as f:
            async with httpx.AsyncClient() as client:
                files = {"file": (file_path.split("/")[-1], f, "application/pdf")}
                response = await client.post(f"{self.base_url}/upload", files=files)
                response.raise_for_status()
                return response.json()

    async def query(self, query_text: str, history: list = None) -> str:
        """Query the RAG system and get response"""
        payload = {
            "query": query_text,
            "history": history or [],
            "k": 3
        }

        full_response = ""
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/query",
                json=payload
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = json.loads(line[6:])
                        if "token" in data:
                            full_response += data["token"]
                        elif "done" in data:
                            break

        return full_response


async def run_evaluation_demo():
    """Run a complete evaluation demo"""
    client = EvaluationClient()

    print("=" * 80)
    print("EVALUATION SYSTEM DEMO")
    print("=" * 80)

    # Step 1: Reset metrics
    print("\n[1] Resetting metrics...")
    reset_result = await client.reset_metrics()
    print(f"   ✓ {reset_result['message']}")

    # Step 2: Check initial metrics
    print("\n[2] Initial metrics:")
    initial_metrics = await client.get_metrics()
    print(f"   Total queries: {initial_metrics['total_queries']}")
    print(f"   Total answers: {initial_metrics['total_answers']}")
    print(f"   Average quality: {initial_metrics['avg_answer_quality']}")

    # Step 3: Upload a document
    print("\n[3] Uploading document...")
    try:
        # Try to upload a test PDF
        pdf_path = "data/V1.pdf"
        upload_result = await client.upload_document(pdf_path)
        print(f"   ✓ {upload_result['message']}")
        print(f"   - Chunks created: {upload_result['chunks']}")
        print(f"   - Pages loaded: {upload_result['pages']}")
    except Exception as e:
        print(f"   ✗ Upload error: {e}")
        return

    # Step 4: Run test queries
    print("\n[4] Running test queries...")
    test_queries = [
        "What is the main topic of this document?",
        "Summarize the key points",
        "Give me a brief overview",
    ]

    for i, query_text in enumerate(test_queries, 1):
        print(f"\n   Query {i}: {query_text}")
        try:
            response = await client.query(query_text)
            print(f"   Response: {response[:150]}...")
        except Exception as e:
            print(f"   Error: {e}")

    # Step 5: Get final metrics
    print("\n[5] Final evaluation metrics:")
    final_metrics = await client.get_metrics()

    print(f"   Total queries: {final_metrics['total_queries']}")
    print(f"   Total tool calls: {final_metrics['total_tool_calls']}")
    print(f"   Total answers: {final_metrics['total_answers']}")
    print(f"   Average iterations: {final_metrics['avg_iterations']}")
    print(f"   Average answer quality: {final_metrics['avg_answer_quality']}")
    print(f"   Average retrieval score: {final_metrics['avg_retrieval_score']}")

    # Step 6: Show last 10 answers
    print("\n[6] Last answers:")
    for i, answer_log in enumerate(final_metrics['answers'][-5:], 1):
        print(f"\n   Answer {i}:")
        print(f"   - Query: {answer_log['query']}")
        print(f"   - Quality Score: {answer_log['quality_score']}")
        print(f"   - Tool Used: {answer_log['tool_used']}")
        print(f"   - Iterations: {answer_log['iterations']}")
        print(f"   - Answer Length: {answer_log['answer_length']}")

    # Step 7: Show tool calls
    print("\n[7] Tool calls made:")
    for i, tool_call in enumerate(final_metrics['tool_calls'][-5:], 1):
        print(f"\n   Call {i}:")
        print(f"   - Tool: {tool_call['tool']}")
        print(f"   - Input: {tool_call['input']}")
        print(f"   - Iteration: {tool_call['iteration']}")

    print("\n" + "=" * 80)
    print("EVALUATION DEMO COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    print("\nMake sure your backend server is running at http://localhost:8000")
    print("Start with: python -m uvicorn src.backend.backend:app --reload")
    print()

    try:
        asyncio.run(run_evaluation_demo())
    except KeyboardInterrupt:
        print("\n\nEvaluation demo cancelled.")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
