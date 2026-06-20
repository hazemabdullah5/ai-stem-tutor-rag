import requests
import streamlit as st

st.set_page_config(page_title="AI STEM Tutor", page_icon="🤖")
st.title("🤖 AI STEM Tutor for Schools")
st.caption("RAG system using local PDFs + Gemini API")

grade_level = st.selectbox(
    "Student level",
    ["Grade 4", "Grade 6", "Grade 8", "Grade 10", "Grade 12", "Beginner", "Advanced"],
    index=2,
)

question = st.text_area("Ask a STEM / Robotics question", height=120)

if st.button("Ask Tutor"):
    if not question.strip():
        st.warning("Please write a question first.")
    else:
        with st.spinner("Thinking..."):
            response = requests.post(
                "http://127.0.0.1:8000/ask",
                json={"question": question, "grade_level": grade_level},
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()

        st.subheader("Answer")
        st.write(result["answer"])

        st.subheader("Sources")
        for source in result["sources"]:
            st.write(f"- {source['source']}, page {source['page']}")

        st.caption(f"Response time: {result['response_time_seconds']} seconds")
