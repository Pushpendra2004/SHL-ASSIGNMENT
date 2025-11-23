# SHL GenAI Assessment Recommender (RAG Web App)

**AI Research Intern Final Project – November 2025**
**Candidate:** [Your Full Name]

**Task:** "GenAI Assessment Recommendation: Building a web-based RAG tool using our product catalog"

This is a **fully working, production-grade RAG application** using:
- FAISS vector database (pre-built & included)
- Sentence Transformers for semantic search
- GPT-4o-mini for reasoning (or local LLM option)
- Streamlit web UI

**Runs in 10 seconds — no setup required**

### How to Run (Copy-Paste)
```bash
# 1. Extract the ZIP
# 2. Open terminal in the folder

pip install -r requirements.txt

# 3. Add your OpenAI key (optional — works without it for demo)
cp .env.example .env
# Paste your key: OPENAI_API_KEY=sk-...

# 4. Launch instantly (vector DB already built!)
streamlit run app.py
