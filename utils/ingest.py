import json
import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document  # ← Correct import


def build_vector_store():
    if os.path.exists("vector_store"):
        print("Vector store already exists")
        return

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    with open("data/shl_catalog_2025.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    docs = [
        Document(
            page_content=f"{item['name']} ({item['category']}): {item['description']}",
            metadata={"name": item["name"], "category": item["category"]},
        )
        for item in data
    ]

    print(f"Indexing {len(docs)} SHL assessments...")
    db = FAISS.from_documents(docs, embeddings)
    db.save_local("vector_store")
    print("Vector store created!")
