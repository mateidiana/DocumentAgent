# How to Run the Evaluation System


## Prerequisites


Make sure you have:

1. **Ollama running** - The LLM backend

2. **Python 3.8+** installed

3. **Your project files** in place


## Step-by-Step Guide


### Step 1: Install Dependencies


Open PowerShell in your project directory and run:


```powershell

cd "D:\Diana\Anul III\Semestrul II\LLMs\DocumentAgent"

pip install -r requirements.txt

```


If `requirements.txt` is empty, install manually:


```powershell

pip install fastapi uvicorn httpx langchain langchain-community langchain-huggingface sentence-transformers chromadb pypdf numexpr python-multipart pydantic pytest pytest-asyncio

```


### Step 2: Start Ollama Server


In a **new PowerShell terminal**, run:


```powershell

ollama serve

```


This starts the Ollama server on `http://localhost:11434`. Leave this running.


### Step 3: Start the Backend Server


In another **new PowerShell terminal**, run:


```powershell

cd "D:\Diana\Anul III\Semestrul II\LLMs\DocumentAgent"

python -m uvicorn src.backend.backend:app --reload --port 8000

```


You should see:

```

INFO:     Uvicorn running on http://127.0.0.1:8000

INFO:     Application startup complete

```


Leave this running too.


### Step 4: Run the Evaluation Demo


In a **third PowerShell terminal**, run:


```powershell

cd "D:\Diana\Anul III\Semestrul II\LLMs\DocumentAgent"

python evaluation_demo.py

```


### Expected Output


You should see something like:


```

================================================================================

EVALUATION SYSTEM DEMO

================================================================================


[1] Resetting metrics...

   ✓ Metrics reset successfully.


[2] Initial metrics:

   Total queries: 0

   Total answers: 0

   Average quality: 0


[3] Uploading document...

   ✓ Indexed 70 chunks from 10 pages.

   - Chunks created: 70

   - Pages loaded: 10


[4] Running test queries...


   Query 1: What is the main topic of this document?

   Response: Based on the document, the main topic is...


   Query 2: Summarize the key points

   Response: The key points include...


   Query 3: Give me a brief overview

   Response: This document provides an overview of...


[5] Final evaluation metrics:

   Total queries: 3

   Total tool calls: 5

   Average iterations: 1.8

   Average answer quality: 0.725

   Average retrieval score: 0.7


[6] Last answers:

   Answer 1:

   - Query: What is the main topic of this document?

   - Quality Score: 0.75

   - Tool Used: search_document

   - Iterations: 2

   - Answer Length: 245


[7] Tool calls made:

   Call 1:

   - Tool: search_document

   - Input: main topic

   - Iteration: 0


================================================================================

EVALUATION DEMO COMPLETE

================================================================================

```


## Quick Test (Without Full Demo)


To quickly test if everything is connected, run this in PowerShell:


```powershell

# Test if backend is running

Invoke-WebRequest -Uri "http://localhost:8000/metrics"

```


Should return JSON with metrics.


## Alternative: Manual Testing


### Test 1: Check if Ollama is running

```powershell

Invoke-WebRequest -Uri "http://localhost:11434/api/tags"

```


### Test 2: Check if Backend is running

```powershell

Invoke-WebRequest -Uri "http://localhost:8000/metrics"

```


### Test 3: Upload a document using Python

```powershell

python -c "

import asyncio

from evaluation_demo import EvaluationClient


async def test():

    client = EvaluationClient()

    result = await client.upload_document('data/V1.pdf')

    print('Upload result:', result)


asyncio.run(test())

"

```


### Test 4: Get metrics

```powershell

python -c "

import asyncio

from evaluation_demo import EvaluationClient


async def test():

    client = EvaluationClient()

    metrics = await client.get_metrics()

    print('Metrics:', metrics)


asyncio.run(test())

"

```


## Troubleshooting


### Error: Connection refused at localhost:11434

**Solution**: Start Ollama server first

```powershell

ollama serve

```


### Error: Connection refused at localhost:8000

**Solution**: Start the backend server

```powershell

python -m uvicorn src.backend.backend:app --reload --port 8000

```


### Error: Module not found

**Solution**: Install dependencies

```powershell

pip install -r requirements.txt

```


### Error: PDF file not found

**Solution**: Make sure your PDF files are in the `data/` folder

```powershell

ls data/

```


### Error: "No document has been uploaded yet"

**Solution**: This is expected if you haven't uploaded a document. The demo script does this automatically.


## Running Unit Tests


To run the evaluation tests:


```powershell

pytest tests/test_evaluation.py -v

```


Or run with coverage:


```powershell

pytest tests/test_evaluation.py --cov=src -v

```


## Monitoring the System


While the demo runs, you can monitor the backend logs in the backend terminal. You'll see:


```

Loading PDF: V1.pdf

Loaded 10 pages

Created 70 chunks

Embedding chunks...

Indexing complete.


[Agent iter 0] output:

I'll help you with that. Let me search the document first...


[Tool: search_document] input: main topic

observation: [Page 1]...


[Agent iter 1] output:

Final Answer: Based on the document, the main topic is...

```


## Summary of Commands


**Terminal 1 - Ollama:**

```powershell

ollama serve

```


**Terminal 2 - Backend:**

```powershell

cd "D:\Diana\Anul III\Semestrul II\LLMs\DocumentAgent"

python -m uvicorn src.backend.backend:app --reload --port 8000

```


**Terminal 3 - Evaluation Demo:**

```powershell

cd "D:\Diana\Anul III\Semestrul II\LLMs\DocumentAgent"

python evaluation_demo.py

```


That's it! The evaluation system will run and show you comprehensive metrics about your RAG system's performance.
