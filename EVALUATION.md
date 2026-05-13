# Evaluation System Documentation


## Overview


The evaluation system is integrated directly into the backend and automatically tracks RAG system performance metrics during document queries.


## Key Metrics Tracked


### 1. **Query Metrics**

- **timestamp**: When the query was made

- **query**: The query text

- **history_length**: Length of conversation history


### 2. **Retrieval Metrics**

- **num_results**: Number of documents retrieved

- **avg_score**: Average relevance score of retrieved documents

- **results**: Details of retrieved documents (content snippet and page)


### 3. **Tool Call Metrics**

- **tool**: Name of the tool called (search_document, summarize_document, calculate)

- **input**: Input provided to the tool

- **observation_length**: Length of the tool's response

- **iteration**: Which agent iteration called the tool


### 4. **Answer Metrics**

- **quality_score**: Estimated quality of the answer (0-1 scale)

- **answer_length**: Length of the final answer

- **tool_used**: Which tool was used to generate the answer

- **iterations**: Number of iterations before reaching final answer


## Quality Scoring Algorithm


The `_evaluate_answer_quality()` method uses the following heuristics:


- **Base score**: 0.5

- **Very short answers** (< 20 chars): -0.3

- **Substantial answers** (> 100 chars): +0.2

- **Uncertainty language** ("don't know", "unclear", etc.): -0.2

- **Specific information** ("page", "chapter", "section"): +0.1


Final score is clamped between 0.0 and 1.0.


## API Endpoints


### Get Metrics

```bash

GET /metrics

```


Returns a JSON object with:

- `total_queries`: Total number of queries processed

- `total_tool_calls`: Total number of tool calls made

- `total_answers`: Total number of answers generated

- `avg_iterations`: Average iterations per query

- `avg_answer_quality`: Average quality score (0-1)

- `avg_retrieval_score`: Average document retrieval score

- `queries`: List of last 10 queries

- `tool_calls`: List of last 10 tool calls

- `answers`: List of last 10 answers


Example response:


{


  "total_queries": 5,


  "total_tool_calls": 7,


  "total_answers": 5,


  "avg_iterations": 2.4,


  "avg_answer_quality": 0.625,


  "avg_retrieval_score": 0.7,


  "queries": [...],


  "tool_calls": [...],


  "answers": [...]


}



### Reset Metrics

```bash

POST /metrics/reset

```


Clears all accumulated metrics. Returns confirmation message.


## Using the Evaluation System


### 1. Via cURL


```bash

# Get metrics

curl http://localhost:8000/metrics


# Reset metrics

curl -X POST http://localhost:8000/metrics/reset

```


### 2. Via Python Client


Use the provided `evaluation_demo.py`:




#from evaluation_demo import EvaluationClient

import asyncio


async def main():

    client = EvaluationClient("http://localhost:8000")

    
    # Reset metrics

    await client.reset_metrics()

    
    # Upload document

    result = await client.upload_document("data/V1.pdf")

    print(f"Uploaded: {result['message']}")

    
    # Query

    response = await client.query("What is this document about?")

    print(f"Response: {response}")

    
    # Get metrics

    metrics = await client.get_metrics()

    print(f"Average quality: {metrics['avg_answer_quality']}")


asyncio.run(main())




### 3. Via Frontend


The frontend can fetch metrics by making API calls:


```javascript

// Get metrics

const response = await fetch('http://localhost:8000/metrics');

const metrics = await response.json();

console.log(metrics);


// Reset metrics

const resetResponse = await fetch('http://localhost:8000/metrics/reset', {

  method: 'POST'

});

```


## Running the Evaluation Demo


```bash

# Make sure your backend is running

python -m uvicorn src.backend.backend:app --reload


# In another terminal, run the demo

python evaluation_demo.py

```


The demo will:

1. Reset metrics

2. Upload a test document

3. Run multiple test queries

4. Display comprehensive evaluation results


## Interpreting Results


### Quality Score (0-1)

- **< 0.3**: Poor quality (very short, uncertain)

- **0.3-0.6**: Moderate quality (adequate but could be better)

- **0.6-0.8**: Good quality (substantial and clear)

- **> 0.8**: Excellent quality (detailed, specific, confident)


### Iterations

- **1-2**: Quick answer (good efficiency)

- **3-4**: Normal (acceptable)

- **5+**: Slow convergence (model struggling)


### Retrieval Score

- **0.0-0.3**: Poor retrieval relevance

- **0.3-0.6**: Moderate relevance

- **0.6+**: Good relevance


## Monitoring System Performance


Use the metrics to:


1. **Detect issues**: Low quality scores or high iteration counts

2. **Optimize prompts**: Adjust system prompt if quality is low

3. **Improve chunking**: If retrieval scores are low, adjust chunk size

4. **Track trends**: Monitor metrics over time to see improvements

5. **Compare models**: Test different LLM models and compare results


## Examples of Metric Logs


### Query Log

```json

{

  "timestamp": "2026-05-13T10:30:45.123456",

  "query": "What is the main topic?",

  "history_length": 0

}

```


### Retrieval Log

```json

{

  "timestamp": "2026-05-13T10:30:45.234567",

  "query": "What is the main topic?",

  "num_results": 3,

  "avg_score": 0.75,

  "results": [

    {

      "content": "Document excerpt...",

      "page": 0

    }

  ]

}

```


### Tool Call Log

```json

{

  "timestamp": "2026-05-13T10:30:45.345678",

  "tool": "search_document",

  "input": "main topic",

  "observation_length": 245,

  "iteration": 0

}

```


### Answer Log

```json

{

  "timestamp": "2026-05-13T10:30:46.456789",

  "query": "What is the main topic?",

  "answer_length": 152,

  "quality_score": 0.7,

  "tool_used": "search_document",

  "iterations": 2

}

```


## Performance Optimization


### If Quality Score is Low:

1. Check if answers contain uncertainty language

2. Verify document chunking is appropriate

3. Consider using a larger, more capable LLM model

4. Review retrieval relevance scores


### If Iterations are High:

1. Simplify the system prompt

2. Make tool descriptions clearer

3. Provide better examples in the prompt


### If Retrieval Score is Low:

1. Adjust chunk size (try 400-800 characters)

2. Increase chunk overlap (try 150-200)

3. Use better embedding model if available

4. Verify PDF is properly loaded


## Advanced Usage


### Custom Quality Scoring


You can modify the `_evaluate_answer_quality()` method in `backend.py` to implement custom scoring based on your requirements:


```python

def _evaluate_answer_quality(self, answer: str) -> float:

    score = 0.5

    
    # Custom criteria

    if "specific data" in answer.lower():

        score += 0.3

    
    # Your custom logic here

    
    return max(0.0, min(1.0, score))

```


### Exporting Metrics


You can save metrics to a file:


import json



metrics_data = await client.get_metrics()


with open("evaluation_results.json", "w") as f:


    json.dump(metrics_data, f, indent=2)


