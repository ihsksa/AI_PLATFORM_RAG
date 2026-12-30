
from app.embedding.embedder import embed_texts
from app.search.vector_store import VectorStore

question = "What are the workplace safety rules?"

query_vector = embed_texts([question])[0]

store = VectorStore()
results = store.search(query_vector, top_k=4)

print("\n========== RETRIEVED CONTEXT ==========")

for i, result in enumerate(results, start=1):
    print(f"\nResult {i}")
    print(f"File: {result['file_name']}")
    print(f"Section: {result['section']}")
    print(f"Pages: {result['pages']}")
    print(f"Similarity: {result['score']:.4f}")
    print(f"Text: {result['text']}")
    print("-" * 60)
