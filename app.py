import streamlit as st
import PyPDF2
import io
import pandas as pd
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="Automated Resume Evaluation System", page_icon="🤖", layout="wide")

# Model load - sirf ek baar
@st.cache_resource
def load_model():
    with st.spinner('🤖 Loading AI Model... First time takes 30 sec'):
        return SentenceTransformer('paraphrase-albert-small-v2')

model = load_model()

st.title("🤖 Automated Resume Evaluation System")
st.caption("AI-powered semantic matching for faster shortlisting")
st.markdown("---")

st.subheader("📄 Upload Resumes")
resume_files = st.file_uploader("Upload PDF resumes", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed")

st.subheader("📋 Job Description")
jd_text = st.text_area("Paste JD here", height=150, label_visibility="collapsed", placeholder="e.g. Python Developer with Django, SQL, 2+ years exp")

def extract_text_from_pdf(pdf_file):
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + " "
        # Limit text to avoid slow model - 2000 words enough
        return " ".join(text.split()[:2000]) if text else ""
    except:
        return ""

def calculate_match_score(resume_text, job_desc):
    if not resume_text.strip() or not job_desc.strip():
        return 0.0
    embeddings = model.encode([resume_text, job_desc], convert_to_tensor=True)
    cosine_score = util.cos_sim(embeddings[0], embeddings[1])
    score = float(cosine_score) * 100
    return round(score, 2)

if st.button("🚀 Analyze Resumes", type="primary", use_container_width=True):
    if resume_files and jd_text:
        progress_bar = st.progress(0)
        status = st.empty()
        results = []

        for idx, resume_file in enumerate(resume_files):
            progress_bar.progress((idx + 1) / len(resume_files))
            status.text(f"🔍 Analyzing {resume_file.name}...")

            resume_text = extract_text_from_pdf(resume_file)

            if not resume_text:
                score = 0.0
                st.warning(f"⚠️ Could not read text from {resume_file.name}. Is it a scanned PDF?")
            else:
                score = calculate_match_score(resume_text, jd_text)

            results.append({
                "Rank": 0,
                "Resume Name": resume_file.name,
                "Match Score %": score
            })

        progress_bar.empty()
        status.empty()

        results.sort(key=lambda x: x["Match Score %"], reverse=True)
        for i, result in enumerate(results, 1):
            result["Rank"] = i

        st.subheader("🏆 Ranked Results")
        st.dataframe(results, use_container_width=True, hide_index=True)

        df = pd.DataFrame(results)
        excel_buffer = io.BytesIO()
        df.to_excel(excel_buffer, index=False, engine='openpyxl')
        excel_buffer.seek(0)

        st.download_button("📥 Download Excel Report", excel_buffer, "Resume_Report.xlsx", use_container_width=True)

    else:
        st.error("⚠️ Please upload resumes and enter Job Description first")