import streamlit as st
import re
import gspread
from google.oauth2.service_account import Credentials
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

#page configuration
st.set_page_config(page_title="INTEL RESUME MATCHBOT", layout="wide")

@st.cache_resource
def load_model():
    return SentenceTransformer("beta-v2")
model = load_model() #loading model

SCOPES = ["https://www.googleapis.com/auth/spreadsheets.readonly"]

creds = Credentials.from_service_account_file(
    "credentials.json", scopes=SCOPES
)
client = gspread.authorize(creds)

SKILLS = {
    "python", "java", "sql", "machine learning", "deep learning",
    "data analysis", "nlp", "aws", "docker", "react",
    "javascript", "flask", "fastapi", "tensorflow", "pytorch"
}
 #with bias filtering
def remove_bias(text):
    text = text.lower()
    patterns = [
        r"name\s*:\s*\w+",
        r"\b(male|female|man|woman)\b",
        r"\b\d{2}\s*(years old|yo)\b",
        r"\b(iit|nit|mit|harvard|stanford)\b"
    ]
    for p in patterns:
        text = re.sub(p, "", text)
    return text

def extract_skills(text):
    return {skill for skill in SKILLS if skill in text}

#using semantics instead of keywords
def semantic_similarity(text1, text2):
    emb = model.encode([text1, text2])
    return cosine_similarity([emb[0]], [emb[1]])[0][0]

#finding score of candidates
def score_resume(resume_text, job_text):
    resume_text = remove_bias(resume_text)
    job_text = remove_bias(job_text)

    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_text)

    matched = resume_skills & job_skills
    missing = job_skills - resume_skills

    skill_score = len(matched) / max(len(job_skills), 1)
    semantic_score = semantic_similarity(resume_text, job_text)

    final_score = (0.65 * semantic_score + 0.35 * skill_score) * 100

    return {
        "final_score": round(final_score, 2),
        "semantic_score": round(semantic_score * 100, 2),
        "skill_match": round(skill_score * 100, 2),
        "matched_skills": list(matched),
        "missing_skills": list(missing)
    }

#ranking candidates
def rank_resumes(resumes, job_description):
    ranked = []
    for i, resume in enumerate(resumes):
        result = score_resume(resume, job_description)
        ranked.append({
            "candidate": f"Candidate {i+1}", **result
        })
    return sorted(ranked, key=lambda x: x["final_score"], reverse=True)

#UI 
st.title("INTEL RESUME MATCHBOT")
st.caption("Google Forms → Google Sheets → AI Ranking")

job_description = st.text_area("Paste Job Description", height=220)

sheet_name = st.text_input(
    "Google Sheet Name (Form Responses)",placeholder="Resume Responses")

resume_column = st.number_input(
    "Resume Text Column Number", min_value=1,value=2)

if st.button("Rank Candidates"):
    if not job_description or not sheet_name:
        st.warning("Please enter job description and sheet name.")
    else:
        sheet = client.open(sheet_name).sheet1
        resumes = sheet.col_values(resume_column)[1:]  # skip header

        results = rank_resumes(resumes, job_description)

        st.success("THE RANKING IS COMPLETE")

        for r in results:
            with st.expander(f"🏅 {r['candidate']} — {r['final_score']}%"):
                st.write("Semantic Match:", r["semantic_score"], "%")
                st.write("Skill Match:", r["skill_match"], "%")
                st.write("Matched Skills:", ", ".join(r["matched_skills"]))
                st.write("Missing Skills:", ", ".join(r["missing_skills"]))

st.markdown("--------")
st.caption("NEW TECHNOLOGY | BROUGHT TO YOU BY TECH FLARES")