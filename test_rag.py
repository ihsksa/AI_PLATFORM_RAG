
from app.services.rag import answer_question

question = "What are the workplace safety rules?"

try:
    result = answer_question(question)

    print("\n========== AI ANSWER ==========")
    print(result["answer"])

    print("\n========== SOURCES ==========")

    for source in result["sources"]:
        print(f"File: {source['file_name']}")
        print(f"Section: {source['section']}")
        print(f"Pages: {source['pages']}")
        print(f"Similarity: {source['similarity']}")
        print("-----------------------")

except Exception as error:
    print("Error:", error)
