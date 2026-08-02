import os
import streamlit as st

from graph import (
    initial_graph,
    interview_graph,
    evaluate_answer_node,
    history_node,
)

# ---------------- Page Config ----------------

st.set_page_config(
    page_title="AI Interview Coach",
    page_icon="🤖",
    layout="wide"
)

# ---------------- Folders ----------------

os.makedirs("uploads", exist_ok=True)

# ---------------- Session State ----------------

if "state" not in st.session_state:
    st.session_state["state"] = None

if "interview_started" not in st.session_state:
    st.session_state["interview_started"] = False

# ---------------- UI ----------------

st.title("🤖 AI Interview Coach")

st.write("Upload your Resume and Job Description to begin.")


# ---------------- Upload Section ----------------

col1, col2 = st.columns(2)

with col1:
    resume = st.file_uploader(
        "📄 Upload Resume",
        type=["pdf"]
    )

with col2:
    jd = st.file_uploader(
        "💼 Upload Job Description (Optional)",
        type=["pdf", "txt"]
    )

# ---------------- Buttons ----------------

col1, col2 = st.columns(2)

with col1:
    analyze = st.button(
        "Analyze Resume",
        use_container_width=True
    )

with col2:
    start = st.button(
        "Start Interview",
        use_container_width=True
    )

# ============================================================
# ANALYZE RESUME
# ============================================================

st.divider()
st.subheader("Analysis")

if analyze:

    if resume is None:

        st.error("Please upload your Resume.")

    else:

        # Save Resume
        resume_path = "uploads/resume.pdf"

        with open(resume_path, "wb") as f:
            f.write(resume.getbuffer())

        # Save JD if uploaded
        jd_path = ""

        if jd is not None:

            extension = jd.name.split(".")[-1]

            jd_path = f"uploads/job_description.{extension}"

            with open(jd_path, "wb") as f:
                f.write(jd.getbuffer())

        st.success("Files uploaded successfully!")

        # Initial State
        state = {

            "resume_path": resume_path,

            "jd_path": jd_path,

            "resume_documents": [],

            "resume_chunks": [],

            "resume_context": "",

            "jd_context": "",

            "resume_analysis": "",

            "missing_skills": "",

            "current_question": "",

            "candidate_answer": "",

            "retrieved_context": "",

            "evaluation": "",

            "score": 0,

            "difficulty": "Medium",

            "interview_history": [],

            "interview_complete": False,

            "question_count": 0,

            "max_questions": 5,

            "final_report": ""

        }

        # Run Initial Graph
        result = initial_graph.invoke(state)

        st.session_state["state"] = result

        st.subheader("Resume Analysis")

        st.markdown(result["resume_analysis"])


# ============================================================
# START INTERVIEW
# ============================================================

if start:

    if st.session_state["state"] is None:

        st.error("Please analyze your resume first.")

    else:

        # Generate first question only once
        if not st.session_state["state"]["current_question"]:

            result = interview_graph.invoke(
                st.session_state["state"]
            )

            st.session_state["state"] = result

        st.session_state["interview_started"] = True


# ============================================================
# INTERVIEW UI
# ============================================================

if st.session_state["interview_started"]:

    state = st.session_state["state"]

    st.divider()

    st.subheader(
        f"Interview Question {state['question_count'] + 1}/{state['max_questions']}"
    )

    st.write(state["current_question"])


    candidate_answer = st.text_area(
        "Your Answer",
        key=f"answer_{state['question_count']}",
        height=200
    )


    col1, col2 = st.columns(2)

    with col1:

        submit = st.button(
            "Submit Answer",
            use_container_width=True
        )

    with col2:

        next_question = st.button(
            "Next Question",
            use_container_width=True
        )


    # ---------------- Submit Answer ----------------

    if submit:

        if candidate_answer.strip() == "":

            st.warning("Please enter your answer before submitting.")

        else:

            state["candidate_answer"] = candidate_answer

            state = evaluate_answer_node(state)

            state = history_node(state)

            st.session_state["state"] = state


            st.success("Answer submitted successfully!")

            st.subheader("Feedback")

            st.write(state["evaluation"])

            st.metric("Score", state["score"])


    # ---------------- Next Question ----------------

    if next_question:

        state = st.session_state["state"]

        if state["question_count"] >= state["max_questions"]:

            st.success("🎉 Interview Completed!")

            st.balloons()

            st.subheader("Final Interview Report")

            st.write("Thanks for completing the mock interview.")

            st.session_state["interview_started"] = False

        else:

            state["current_question"] = ""

            result = interview_graph.invoke(state)

            st.session_state["state"] = result

            st.rerun()
