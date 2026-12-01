import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("AI Resume Matcher")

resume = st.text_area("Enter Resume")
job = st.text_area("Enter Job Description")

if st.button("Check Match"):
    if resume.strip() and job.strip():
        try:
            vectors = TfidfVectorizer().fit_transform([resume, job])
            score = cosine_similarity(vectors[0], vectors[1])[0][0]

            st.metric("Match Score", f"{score*100:.2f}%")
            st.progress(float(score))
        except ValueError:
            st.warning("Enter meaningful text.")
    else:
        st.warning("Please enter both inputs.")
