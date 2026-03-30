import json
import os
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import chromadb

DATA_DIR = Path("data")

# ── Read all .txt and .pdf files from data/ ───────────────────────────
def load_documents(data_dir: Path) -> str:
    full_text = ""
    files_found = list(data_dir.glob("*.txt")) + list(data_dir.glob("*.pdf"))

    if not files_found:
        raise FileNotFoundError(f"No .txt or .pdf files found in {data_dir}/")

    for file in files_found:
        print(f"  📄 Reading: {file.name}")
        if file.suffix == ".txt":
            full_text += file.read_text(encoding="utf-8") + "\n\n"
        elif file.suffix == ".pdf":
            reader = PdfReader(str(file))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text += page_text + "\n\n"

    return full_text.strip()

print("📂 Loading documents from data/...")
text = load_documents(DATA_DIR)
print(f"   Total characters loaded: {len(text)}\n")

# ── Chunking ──────────────────────────────────────────────────────────
# chunk_size=450 keeps each visa Q&A answer intact (avg ~250-400 chars)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=450,
    chunk_overlap=60
)
chunks = splitter.split_text(text)
print(f"✂️  Split into {len(chunks)} chunks\n")

# ── Embedding model ───────────────────────────────────────────────────
print("🔢 Generating embeddings...")
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(chunks, show_progress_bar=True)

# ── Vector DB (ChromaDB) ──────────────────────────────────────────────
client = chromadb.PersistentClient(path="./chroma_db")

try:
    client.delete_collection(name="docs")
except Exception:
    pass

collection = client.get_or_create_collection(name="docs")

for i, chunk in enumerate(chunks):
    collection.add(
        documents=[chunk],
        embeddings=[embeddings[i].tolist()],
        ids=[str(i)]
    )

# ── Save raw chunks for BM25 ─────────────────────────────────────────
with open("data/chunks.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print(f"\n✅ Ingestion complete.")
print(f"   • Stored {len(chunks)} chunks in ChromaDB (vector search)")
print(f"   • Saved  {len(chunks)} chunks to data/chunks.json  (BM25 keyword search)")