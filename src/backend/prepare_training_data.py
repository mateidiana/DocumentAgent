"""
Prepare training data from collected RLHF feedback.

Reads feedback.jsonl, filters positive examples, and produces:
  - training_data.jsonl  — formatted for fine-tuning
  - Modelfile            — Ollama model definition

Run from the backend folder:
    python prepare_training_data.py
"""

import json
import os

FEEDBACK_FILE = "feedback.jsonl"
TRAINING_FILE = "training_data.jsonl"
MODELFILE     = "Modelfile"
BASE_MODEL    = "llama3.2"
CUSTOM_MODEL  = "documentagent"
MIN_POSITIVE  = 3  # minimum positive examples needed before fine-tuning makes sense


def load_feedback() -> list[dict]:
    if not os.path.exists(FEEDBACK_FILE):
        print(f"No {FEEDBACK_FILE} found. Use the app and rate some responses first.")
        return []
    entries = []
    with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return entries


def prepare_training_data(feedback: list[dict]) -> list[dict]:
    """
    Filter positive-rated examples and format them as instruction-response pairs.
    Negative examples are excluded — they represent bad responses we don't want to reinforce.
    """
    positive = [f for f in feedback if f.get("rating") == 1]
    negative = [f for f in feedback if f.get("rating") == -1]

    print(f"Total feedback: {len(feedback)}")
    print(f"  Positive (will train on): {len(positive)}")
    print(f"  Negative (will skip):     {len(negative)}")

    if len(positive) < MIN_POSITIVE:
        print(f"\nNeed at least {MIN_POSITIVE} positive examples to fine-tune.")
        print(f"Currently have {len(positive)}. Keep using the app and rating responses.")
        return []

    training = []
    for entry in positive:
        training.append({
            "prompt": entry["query"],
            "response": entry["answer"],
            "source": "user_feedback",
            "timestamp": entry.get("timestamp", ""),
        })

    return training


def write_training_data(training: list[dict]):
    with open(TRAINING_FILE, "w", encoding="utf-8") as f:
        for example in training:
            f.write(json.dumps(example) + "\n")
    print(f"\nWrote {len(training)} training examples to {TRAINING_FILE}")


def write_modelfile(training: list[dict]):
    """
    Create an Ollama Modelfile that:
    1. Starts from the base model
    2. Sets a system prompt tuned for document Q&A
    3. Embeds the positive Q&A pairs as few-shot examples
    """
    examples_text = ""
    for i, ex in enumerate(training[:10], 1):  # cap at 10 examples in the prompt
        examples_text += f"\nExample {i}:\nUser: {ex['prompt']}\nAssistant: {ex['response']}\n"

    system_prompt = f"""You are a helpful document Q&A assistant. You answer questions based strictly on the content of uploaded documents.

Key behaviors:
- Always search the document before answering
- Only state facts that appear in the document
- If information is not in the document, say so clearly
- Be concise and precise

Here are examples of high-quality responses that users have rated positively:
{examples_text}

Follow this style and quality in your responses."""

    modelfile_content = f"""FROM {BASE_MODEL}

SYSTEM \"\"\"{system_prompt}\"\"\"

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.1
"""

    with open(MODELFILE, "w", encoding="utf-8") as f:
        f.write(modelfile_content)
    print(f"Wrote {MODELFILE}")


def main():
    print("=" * 50)
    print("FINE-TUNING DATA PREPARATION")
    print("=" * 50)

    feedback = load_feedback()
    if not feedback:
        return

    training = prepare_training_data(feedback)
    if not training:
        return

    write_training_data(training)
    write_modelfile(training)

    print("\n" + "=" * 50)
    print("NEXT STEPS")
    print("=" * 50)
    print(f"\n1. Create the custom model in Ollama:")
    print(f"   ollama create {CUSTOM_MODEL} -f Modelfile")
    print(f"\n2. Test it:")
    print(f"   ollama run {CUSTOM_MODEL} \"What is this document about?\"")
    print(f"\n3. Switch the backend to use it:")
    print(f"   Set OLLAMA_MODEL = \"{CUSTOM_MODEL}\" in backend.py")
    print(f"\n4. To go back to the base model:")
    print(f"   Set OLLAMA_MODEL = \"{BASE_MODEL}\" in backend.py")


if __name__ == "__main__":
    main()