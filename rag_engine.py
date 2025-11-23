from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()


class SHLRAGRecommender:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.db = FAISS.load_local(
            "vector_store", self.embeddings, allow_dangerous_deserialization=True
        )

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Add GEMINI_API_KEY to .env")

        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", google_api_key=api_key, temperature=0.0
        )

        template = """You are a senior SHL assessment expert.

Recommend the best assessments from the retrieved list.

For each:
• Assessment name
• Category
• 1-2 sentence justification

Retrieved assessments:
{context}

User request: {question}

Answer professionally and concisely:"""

        prompt = PromptTemplate.from_template(template)
        retriever = self.db.as_retriever(search_kwargs={"k": 6})

        self.chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def answer(self, query: str) -> str:
        return self.chain.invoke(query)
