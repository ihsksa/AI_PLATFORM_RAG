
from app.embedding.embedder import embed_texts
from app.search.vector_store import VectorStore

# Sample document chunks
chunks = [
    {
        "doc_id": "test001",
        "file_name": "Employee_Handbook.pdf",
        "source": "gdrive",
        "chunk_index": 0,
        "text": "Employees must follow workplace safety rules.",
        "pages": [1],
        "section": "Health and Safety"
    },
    {
        "doc_id": "test001",
        "file_name": "Employee_Handbook.pdf",
        "source": "gdrive",
        "chunk_index": 1,
        "text": "Employees should follow the company dress code.",
        "pages": [2],
        "section": "Dress Code"
    },
    {
        "doc_id": "test002",
        "file_name": "Refund_Policy.pdf",
        "source": "gdrive",
        "chunk_index": 0,
        "text": "Customers can request refunds according to company policy.",
        "pages": [1],
        "section": "Refunds"
    }
]

# Generate embeddings.
texts = [chunk["text"] for chunk in chunks]
vectors = embed_texts(texts)

# Save to storage.
store = VectorStore()
store.add_chunks(chunks, vectors)

print("Chunks saved successfully!")

# Search for relevant information.
query = "What are the workplace safety rules?"

query_vector = embed_texts([query])

results = store.search(
    query_vector[0],
    top_k=2
)

print("\nSearch results:")

for result in results:

    print("\nFile:", result["file_name"])
    print("Section:", result["section"])
    print("Pages:", result["pages"])
    print("Similarity:", round(result["score"], 4))
    print("Text:", result["text"])

# Test persistence by reopening the store.
store_again = VectorStore()

print("\nPersistence test:")
print("Total indexed vectors:", store_again.index.ntotal)
