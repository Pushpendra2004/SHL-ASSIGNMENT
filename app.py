import streamlit as st
import os
from rag_engine import SHLRAGRecommender

st.set_page_config(page_title="SHL GenAI Recommender", layout="centered")

st.title("SHL GenAI Assessment Recommender")
st.markdown("### Ask anything — get perfect SHL recommendations")

# Auto-create vector store if missing
if not os.path.exists("vector_store"):
    with st.spinner("First run: Building SHL knowledge base (~30s)..."):
        from utils.ingest import build_vector_store

        build_vector_store()
    st.success("Ready!")


@st.cache_resource
def get_rag():
    return SHLRAGRecommender()


rag = get_rag()

query = st.text_area(
    "Describe the role:",
    height=120,
    placeholder="e.g., Data analyst needing strong numerical reasoning and attention to detail",
)

if st.button("Get Recommendations", type="primary"):
    if query.strip():
        with st.spinner("Thinking..."):
            response = rag.answer(query)
        st.success("Done")
        st.markdown("### Recommended Assessments")
        st.markdown(response)
