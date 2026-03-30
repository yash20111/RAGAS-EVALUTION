"""
Phase 3 — RAGAS Evaluation
Measures 4 metrics on your RAG pipeline:
  • Faithfulness         — does the answer stick to the retrieved chunks?
  • Answer Relevancy     — does the answer actually address the question?
  • Context Precision    — are the retrieved chunks actually needed?
  • Context Recall       — did retrieval find everything needed to answer?
"""

import json
import time
from datetime import datetime
from retrieve import ask_question

# ── RAGAS imports ─────────────────────────────────────────────────────
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from datasets import Dataset

# ── Configure LLM judge (Groq) ────────────────────────────────────────
GROQ_API_KEY = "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"

# Use a larger model as judge — small models give noisy RAGAS scores
groq_llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
    temperature=0.0,
    max_retries=3,
)
ragas_llm = LangchainLLMWrapper(groq_llm)

# Use same embedding model as the RAG pipeline for consistency
ragas_embeddings = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
)

# Assign LLM + embeddings to each metric
for metric in [faithfulness, answer_relevancy, context_precision, context_recall]:
    metric.llm = ragas_llm
    metric.embeddings = ragas_embeddings

# ── Load test questions ───────────────────────────────────────────────
print("📋 Loading test questions...")
with open("data/test_questions.json", "r", encoding="utf-8") as f:
    test_data = json.load(f)

print(f"   Found {len(test_data)} test questions\n")

# ── Run RAG pipeline on every test question ───────────────────────────
questions       = []
ground_truths   = []
answers         = []
contexts_list   = []

print("🔍 Running RAG pipeline on all test questions...")
print("-" * 60)

for i, item in enumerate(test_data):
    question     = item["question"]
    ground_truth = item["ground_truth"]

    print(f"\n[{i+1}/{len(test_data)}] {question}")

    try:
        answer, relevant_chunks = ask_question(question)

        # relevant_chunks is a list of (chunk_text, score) tuples
        context_texts = [chunk for chunk, _ in relevant_chunks]

        if not context_texts:
            # If retrieval returned nothing, use a placeholder
            context_texts = ["No relevant context found."]
            answer = "I don't know based on the provided data."

        print(f"    ✅ Answer: {answer[:80]}{'...' if len(answer) > 80 else ''}")

    except Exception as e:
        print(f"    ❌ Error: {e}")
        context_texts = ["Error during retrieval."]
        answer = "Error"

    questions.append(question)
    ground_truths.append(ground_truth)
    answers.append(answer)
    contexts_list.append(context_texts)

    # Delay between questions to avoid Groq rate limits
    time.sleep(2)

print("\n" + "-" * 60)
print(f"\n✅ RAG pipeline complete. Running RAGAS evaluation...\n")

# ── Build RAGAS dataset ───────────────────────────────────────────────
ragas_dataset = Dataset.from_dict({
    "question":   questions,
    "answer":     answers,
    "contexts":   contexts_list,
    "ground_truth": ground_truths
})

# ── Run RAGAS evaluation ──────────────────────────────────────────────
# max_concurrency=1 prevents Groq rate-limit TimeoutErrors
# (RAGAS fires 3 parallel LLM calls per metric by default)
result = evaluate(
    ragas_dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    raise_exceptions=False,
)

# ── Display results ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("📊 RAGAS EVALUATION RESULTS")
print("=" * 60)

metric_names = {
    "faithfulness":       "Faithfulness       (no hallucination)",
    "answer_relevancy":   "Answer Relevancy   (answers the question)",
    "context_precision":  "Context Precision  (retrieved chunks are useful)",
    "context_recall":     "Context Recall     (all info retrieved)",
}

scores = {}
for key, label in metric_names.items():
    raw = result[key]

    # Newer RAGAS returns list of per-question scores — average them
    if isinstance(raw, list):
        valid = [x for x in raw if x is not None and x == x]  # drop None and NaN
        score = sum(valid) / len(valid) if valid else 0.0
    elif raw is None or (isinstance(raw, float) and raw != raw):  # None or NaN
        score = 0.0
    else:
        score = float(raw)

    scores[key] = score
    bar = "█" * int(score * 20)
    print(f"  {label:<45} {score:.4f}  |{bar:<20}|")

avg = sum(scores.values()) / len(scores)
print("-" * 60)
print(f"  {'Overall Average':<45} {avg:.4f}")
print("=" * 60)


# ── Grade ─────────────────────────────────────────────────────────────
if avg >= 0.85:
    grade = "🏆 Excellent — Production ready!"
elif avg >= 0.70:
    grade = "✅ Good — Minor improvements possible"
elif avg >= 0.55:
    grade = "⚠️  Fair — Needs tuning"
else:
    grade = "❌ Poor — Review chunking and retrieval"

print(f"\n  {grade}\n")

# ── Save results to JSON ──────────────────────────────────────────────
output = {
    "evaluated_at": datetime.now().isoformat(),
    "num_questions": len(test_data),
    "scores": scores,
    "average": avg,
    "grade": grade
}

with open("evaluation_results.json", "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print(f"  💾 Results saved to evaluation_results.json\n")
