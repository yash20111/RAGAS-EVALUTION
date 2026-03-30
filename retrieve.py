import json
import requests
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import chromadb

# ── Load models (done once at startup) ───────────────────────────────
print("Loading embedding model...")
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

print("Loading cross-encoder re-ranker...")
cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

# ── Connect to vector DB ──────────────────────────────────────────────
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="docs")

# ── Load raw chunks for BM25 ─────────────────────────────────────────
with open("data/chunks.json", "r", encoding="utf-8") as f:
    all_chunks = json.load(f)

# Build BM25 index (tokenise by whitespace)
tokenised_corpus = [chunk.lower().split() for chunk in all_chunks]
bm25 = BM25Okapi(tokenised_corpus)

# ── Load prompts ──────────────────────────────────────────────────────
with open("prompts.json", "r", encoding="utf-8") as f:
    prompts = json.load(f)


# ─────────────────────────────────────────────────────────────────────
def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> list[str]:
    """
    Merge multiple ranked chunk lists using Reciprocal Rank Fusion.
    Higher RRF score = more relevant.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked):
            scores[chunk] = scores.get(chunk, 0.0) + 1.0 / (k + rank + 1)
    # Sort by descending score, return deduplicated chunk texts
    return [chunk for chunk, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


# ─────────────────────────────────────────────────────────────────────
def ask_question(query: str, top_k: int = 8, final_k: int = 4):
    """
    Full Phase 2 retrieval pipeline:
      1. BM25 keyword retrieval
      2. ChromaDB vector retrieval
      3. Reciprocal Rank Fusion (merge + deduplicate)
      4. Cross-encoder re-ranking
      5. LLM answer generation with citations
    """

    # ── 1. BM25 retrieval ──────────────────────────────────────────
    tokenised_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenised_query)
    # Pair each chunk with its BM25 score, sort descending
    bm25_ranked = [
        chunk for _, chunk in sorted(
            zip(bm25_scores, all_chunks), key=lambda x: x[0], reverse=True
        )
    ][:top_k]

    # ── 2. Vector (semantic) retrieval ────────────────────────────
    query_embedding = embed_model.encode([query]).tolist()
    vector_results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents"]
    )
    vector_ranked = vector_results["documents"][0]

    # ── 3. Reciprocal Rank Fusion ─────────────────────────────────
    fused_chunks = reciprocal_rank_fusion([bm25_ranked, vector_ranked])

    # ── 4. Cross-encoder re-ranking ───────────────────────────────
    if not fused_chunks:
        return "I don't know based on the provided data.", []

    pairs = [(query, chunk) for chunk in fused_chunks]
    ce_scores = cross_encoder.predict(pairs)

    # Zip chunks with their cross-encoder scores, sort descending
    scored_chunks = sorted(
        zip(fused_chunks, ce_scores),
        key=lambda x: x[1],
        reverse=True
    )

    # Print re-ranked debug info
    print("\n--- Re-ranked Chunks (Cross-Encoder) ---")
    for i, (chunk, score) in enumerate(scored_chunks):
        print(f"\nRank {i+1} | Score: {score:.4f}\n{chunk}")

    # Keep only chunks with a positive cross-encoder score
    # (negative score = the chunk is NOT relevant to the query)
    # ms-marco scores domain-specific content lower than web queries;
    # -3.0 keeps relevant chunks while still blocking truly unrelated ones
    RELEVANCE_THRESHOLD = -3.0
    relevant_chunks = [
        (chunk, score) for chunk, score in scored_chunks
        if score > RELEVANCE_THRESHOLD
    ][:final_k]

    if not relevant_chunks:
        return "I don't know based on the provided data.", []

    # ── 5. Build prompt & call LLM ───────────────────────────────
    context_parts = []
    for i, (chunk, score) in enumerate(relevant_chunks):
        context_parts.append(f"[Chunk {i+1} | relevance score: {score:.2f}]\n{chunk}")

    context = "\n\n".join(context_parts)

    prompt = prompts["qa_prompt"].format(context=context, query=query)

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": "Bearer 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",
        "Content-Type": "application/json"
    }
    data = {
        "model": "llama-3.1-8b-instant",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0   # deterministic — no creative guessing
    }

    response = requests.post(url, headers=headers, json=data)
    resp_json = response.json()

    if "choices" not in resp_json:
        raise Exception(f"❌ Groq API Error: {resp_json}")

    answer = resp_json["choices"][0]["message"]["content"]

    # Return answer + list of (chunk_text, score) tuples
    return answer, relevant_chunks