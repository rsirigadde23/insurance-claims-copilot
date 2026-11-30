import streamlit as st
import json
from typing import List
from pydantic import BaseModel

from utils.pdf_parser import extract_text
from utils.chunking import create_chunks
from utils.embeddings import generate_emebeddings
from utils.llm import summarize_policy


# ========================================
# Pydantic Models
# ========================================

class PolicyOverview(BaseModel):
    insurer: str
    named_insureds: List[str] = []
    policy_number: str
    policy_period: str
    transaction_type: str = ""
    total_premium: str
    change_vs_expiring: str = ""


class Coverage(BaseModel):
    name: str
    key_limits: str
    deductible_retention: str
    premium: str


class InsuranceAnalysis(BaseModel):
    policy_overview: PolicyOverview
    coverage_summary: List[Coverage]


# ========================================
# Streamlit Config
# ========================================

st.set_page_config(
    page_title="Insurance Claims Copilot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Insurance Claims Copilot")

st.write(
    "Upload an insurance policy document and generate an AI-powered analysis."
)

# ========================================
# File Upload
# ========================================

uploaded_file = st.file_uploader(
    "Upload Insurance PDF",
    type=["pdf"]
)

if uploaded_file:

    st.success("Document uploaded successfully")

    # ========================================
    # Text Extraction
    # ========================================

    text = extract_text(uploaded_file)

    # ========================================
    # Chunking
    # ========================================

    chunks = create_chunks(text)

    # ========================================
    # Embeddings
    # ========================================

    embeddings = generate_emebeddings(chunks)

    # ========================================
    # Chunk Statistics
    # ========================================

    st.header("📊 Chunk Statistics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Characters",
        len(text)
    )

    col2.metric(
        "Total Chunks",
        len(chunks)
    )

    col3.metric(
        "Embedding Dimensions",
        len(embeddings[0])
    )

    # ========================================
    # Chunk Preview
    # ========================================

    with st.expander("🔍 Preview Chunks"):

        for i, chunk in enumerate(chunks[:3]):

            st.write(f"### Chunk {i+1}")

            st.write(
                f"Chunk Length: {len(chunk)} characters"
            )

            st.text(chunk[:1000])

    # ========================================
    # Embedding Preview
    # ========================================

    with st.expander("🧠 Sample Embedding"):

        st.write(
            "First 10 values of first vector"
        )

        st.write(
            embeddings[0][:10]
        )

        st.write(
            f"Total Embeddings Generated: {len(embeddings)}"
        )

    # ========================================
    # Policy Analysis
    # ========================================

    if st.button("Analyze Document"):

        with st.spinner("Analyzing document..."):

            summary = summarize_policy(text)

            try:

                validated = InsuranceAnalysis.model_validate_json(
                    summary
                )

                data = validated.model_dump()

            except Exception as e:

                st.error(
                    f"Validation Error: {e}"
                )

                st.subheader("Raw Response")

                st.code(summary)

                st.stop()

        # ========================================
        # Policy Overview
        # ========================================

        if data.get("policy_overview"):

            po = data["policy_overview"]

            st.header("🏢 Policy Overview")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Insurer",
                    po.get("insurer", "Not stated")
                )

                st.metric(
                    "Policy Number",
                    po.get("policy_number", "Not stated")
                )

                st.metric(
                    "Policy Period",
                    po.get("policy_period", "Not stated")
                )

            with col2:

                st.metric(
                    "Total Premium",
                    po.get("total_premium", "Not stated")
                )

                st.metric(
                    "Transaction Type",
                    po.get("transaction_type", "Not stated")
                )

                st.metric(
                    "Premium Change",
                    po.get("change_vs_expiring", "Not stated")
                )

            if po.get("named_insureds"):

                st.subheader("Named Insureds")

                for insured in po["named_insureds"]:

                    st.write("•", insured)

        # ========================================
        # Coverage Summary
        # ========================================

        if data.get("coverage_summary"):

            st.header("🛡 Coverage Summary")

            for coverage in data["coverage_summary"]:

                with st.expander(
                    coverage.get("name", "Coverage")
                ):

                    st.write(
                        f"**Key Limits:** {coverage.get('key_limits','Not stated')}"
                    )

                    st.write(
                        f"**Deductible / Retention:** {coverage.get('deductible_retention','Not stated')}"
                    )

                    st.write(
                        f"**Premium:** {coverage.get('premium','Not stated')}"
                    )

        # ========================================
        # Raw Response
        # ========================================

        with st.expander("🔍 Raw AI Response"):

            try:

                st.json(
                    json.loads(summary)
                )

            except Exception:

                st.code(summary)