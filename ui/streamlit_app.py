import streamlit as st
import requests
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📄 Resume Analyzer")
    st.markdown("**AI-Powered Job Matching**")
    st.divider()
    try:
        r = requests.get(f"{API_URL}/resume/health", timeout=3)
        data = r.json()
        if data.get("models_loaded"):
            st.success("✅ API Connected")
        else:
            st.warning("⚠️ Models not trained")
            st.caption(data.get("message", ""))
    except:
        st.error("❌ API Offline\nStart with:\nuvicorn app.main:app --reload --port 8000")
    st.divider()
    st.markdown("**How to use:**")
    st.markdown("1. Upload your resume (PDF/DOCX)\n2. Click Analyze\n3. View results & job matches")

# ── Main ─────────────────────────────────────────────────────────────────────
st.title("🔍 Intelligent Resume Analyzer")
st.markdown("Upload your resume to get AI-powered job category prediction and personalized job recommendations.")

uploaded_file = st.file_uploader("Upload Resume (PDF or DOCX)", type=["pdf", "docx", "txt"])

if uploaded_file:
    col1, col2, col3 = st.columns([1, 1, 1])
    col1.metric("File", uploaded_file.name)
    col2.metric("Size", f"{uploaded_file.size / 1024:.1f} KB")
    col3.metric("Type", uploaded_file.type.split("/")[-1].upper())

    if st.button("🚀 Analyze Resume", type="primary", use_container_width=True):
        with st.spinner("Analyzing your resume... This may take a few seconds."):
            try:
                response = requests.post(
                    f"{API_URL}/resume/analyze",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                    timeout=60,
                )
                if response.status_code == 200:
                    result = response.json()
                    st.success(f"✅ Analysis complete in {result['processing_time_ms']} ms")

                    # ── Profile ──
                    st.subheader("👤 Candidate Profile")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Name", result["name"])
                    c2.metric("Email", result["email"] or "Not found")
                    c3.metric("Phone", result["phone"] or "Not found")
                    c4.metric("Experience", f"{result['experience_years']} yrs")

                    st.divider()

                    # ── Predictions ──
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.subheader("🤖 ML Prediction")
                        st.info(f"**{result['predicted_category']}** ({result['category_confidence']*100:.1f}%)")
                        top_preds = result.get("top_predictions", [])
                        if top_preds:
                            df_pred = pd.DataFrame(top_preds)
                            fig = px.bar(df_pred, x="confidence", y="category", orientation='h',
                                         color="confidence", color_continuous_scale="Blues",
                                         title="Top Category Predictions")
                            fig.update_layout(height=250, margin=dict(t=40, b=20))
                            st.plotly_chart(fig, use_container_width=True)
                    with col_b:
                        st.subheader("🧠 Neural Network Prediction")
                        st.info(f"**{result['neural_predicted_category']}** ({result['neural_confidence']*100:.1f}%)")
                        skills = result.get("skills", [])
                        if skills:
                            st.markdown("**Detected Skills:**")
                            skill_html = " ".join([f'<span style="background:#1f77b4;color:white;padding:3px 8px;border-radius:12px;margin:3px;display:inline-block;font-size:0.8em">{s}</span>' for s in skills])
                            st.markdown(skill_html, unsafe_allow_html=True)

                    st.divider()

                    # ── Recommendations ──
                    st.subheader("💼 Job Recommendations")
                    recs = result.get("recommendations", [])
                    if recs:
                        df_recs = pd.DataFrame(recs)
                        fig2 = px.bar(df_recs, x="title", y="match_score",
                                      color="match_score", color_continuous_scale="Viridis",
                                      title="Job Match Scores", labels={"match_score": "Score", "title": "Job"})
                        fig2.update_layout(height=300)
                        st.plotly_chart(fig2, use_container_width=True)

                        for i, job in enumerate(recs):
                            with st.expander(f"{'🥇' if i==0 else '🥈' if i==1 else '🥉' if i==2 else '📌'} {job['title']} — {job['category']} | Match: {job['match_score']*100:.1f}%"):
                                j1, j2, j3 = st.columns(3)
                                j1.metric("Skill Overlap", f"{job['skill_overlap_pct']}%")
                                j2.metric("Exp. Required", f"{job['experience_years']} yrs")
                                j3.metric("Match Score", f"{job['match_score']*100:.1f}%")
                                st.markdown(f"**Description:** {job['description']}")
                                if job["matched_skills"]:
                                    st.success(f"✅ Matched: {', '.join(job['matched_skills'])}")
                                if job["missing_skills"]:
                                    st.warning(f"📚 To learn: {', '.join(job['missing_skills'])}")
                    else:
                        st.info("No recommendations found.")

                    with st.expander("📋 Raw JSON Response"):
                        st.json(result)

                elif response.status_code == 503:
                    st.error("Models not trained yet. Run: python ml/train_classifier.py")
                else:
                    st.error(f"API Error {response.status_code}: {response.text}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API. Make sure FastAPI is running on port 8000.")
            except Exception as e:
                st.error(f"Unexpected error: {e}")
else:
    st.info("👆 Upload a PDF or DOCX resume to get started.")
    st.markdown("""
    ### What this tool does:
    | Feature | Description |
    |---|---|
    | 📝 Resume Parsing | Extracts name, email, phone, skills |
    | 🤖 ML Classification | Predicts your job category using Gradient Boosting |
    | 🧠 Neural Network | Second opinion from a deep learning model |
    | 💼 Job Matching | Ranks jobs by skill overlap + text similarity |
    | 📊 Visualizations | Interactive charts for predictions and matches |
    """)