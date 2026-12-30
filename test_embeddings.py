
from app.embedding.embedder import embed_texts

texts = [
    "Employees must follow workplace safety rules.",
    "The company provides annual leave to employees.",
    "Refunds are processed according to company policy."
]

vectors = embed_texts(texts)

print("Embedding successful!")
print("Shape:", vectors.shape)
print("Data type:", vectors.dtype)
print("First vector:", vectors[0][:10])

print(
    "Vector norms:",
    [round(float(x), 4) for x in
     __import__("numpy").linalg.norm(vectors, axis=1)]
)
