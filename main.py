from retrieve import ask_question

print("\n🚀 Phase 2 RAG — Hybrid Retrieval + Cross-Encoder Re-ranking")
print("Type your question and press Enter. Type 'exit' to quit.\n")

while True:
    query = input("Ask something: ").strip()

    if not query:
        continue

    if query.lower() == "exit":
        print("Goodbye!")
        break

    answer, relevant_chunks = ask_question(query)

    print("\n" + "="*60)
    print("🧠 Answer:")
    print(answer)

    print("\n📚 Retrieved & Re-ranked Sources:")
    if relevant_chunks:
        for i, (chunk, score) in enumerate(relevant_chunks):
            print(f"\n  Chunk {i+1} (relevance score: {score:.4f}):")
            print(f"  \"{chunk}\"")
    else:
        print("  (no relevant chunks found)")
    print("="*60)