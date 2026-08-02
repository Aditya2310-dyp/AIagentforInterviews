from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from rag import load_pdf

from langchain_ollama import ChatOllama

import re

from rag import (
    load_pdf,
    chunk_documents,
    create_vector_store,
    retrieve_context
)

from prompts import (
    resume_analysis_prompts,
    question_generation_prompt,
    evaluation_prompt,
)

import json

from langgraph.types import Command

llm = ChatOllama(model ='qwen3')

class InterviewState(TypedDict):

    # -----------------------------
    # File Paths
    # -----------------------------

    resume_path: str

    jd_path: str


    # -----------------------------
    # Resume Data
    # -----------------------------

    resume_documents: list

    resume_chunks: list

    resume_context: str

    jd_context: str


    # -----------------------------
    # Analysis
    # -----------------------------

    resume_analysis: str

    missing_skills: str


    # -----------------------------
    # Interview
    # -----------------------------

    current_question: str

    candidate_answer: str

    retrieved_context: str


    # -----------------------------
    # Evaluation
    # -----------------------------

    evaluation: str

    score: float

    difficulty: str

    interview_history: list

    interview_complete: bool

    question_count:int

    max_questions:int

    final_report: str

def load_resume(state:InterviewState):
    print('Loading Resume...')

    documents = load_pdf(
        state["resume_path"]
    )

    state ['resume_documents'] = documents

    return state

def create_vectorstore_node(state: InterviewState):

    print("Creating Vector Store...")

    chunks = chunk_documents(

        state["resume_documents"]

    )

    state["resume_chunks"] = chunks

    create_vector_store(chunks)

    return state

def load_jd_node(state: InterviewState):

    jd = load_pdf(

        state["jd_path"]

    )

    context = ""

    for page in jd:

        context += page.page_content

        context += "\n"

    state["jd_context"] = context

    return state


def analyze_resume_node(state: InterviewState):

    resume_text = ""

    for doc in state["resume_documents"]:

        resume_text += doc.page_content

        resume_text += "\n"

    prompt = resume_analysis_prompts(

        resume_text,

        state["jd_context"]

    )

    response = llm.invoke(prompt)

    state["resume_analysis"] = response.content

    return state

def generate_question_node(state: InterviewState):

    print("Generating Interview Question...")

    context = retrieve_context(

        state["resume_analysis"]

    )

    state["retrieved_context"] = context

    prompt = question_generation_prompt(

        context,

        state["difficulty"]

    )

    response = llm.invoke(prompt)

    state["current_question"] = response.content

    return state

def evaluate_answer_node(state: InterviewState):

    print("Evaluating Candidate...")

    prompt = evaluation_prompt(

        question=state["current_question"],
        answer=state["candidate_answer"],
        context=state["retrieved_context"]

    )

    response = llm.invoke(prompt)

    feedback = response.content

    # Store the feedback directly
    state["evaluation"] = feedback

    #extract normal markdown feedback in UI
    score_match = re.search(
        r"Overall Score.*?(\\d+(?:\\.\\d+)?)",
        feedback,
        re.IGNORECASE | re.DOTALL

    )

    if score_match:
        state["score"] = float(score_match.group(1))
    else:
        state["score"] = 0

    return state

def generate_report_node(state:InterviewState):
    print("Generating Final Report ..")

    history=""

    for interview in state["interview_history"]:
        history+=f"""

Question:
{interview['question']}

Answer:
{interview['answer']}

Score:
{interview['score']}

"""

    prompt = f"""
You are a Senior Technical Interviewer.

Here is the interview history.

{history}

Generate a final report.

Include:

1. Overall Performance

2. Strong Areas

3. Weak Areas

4. Skills to Improve

5. Final Rating out of 10

Return in markdown.
"""

    response = llm.invoke(prompt)

    state["final_report"] = response.content

    return state

def history_node(state: InterviewState):

    history = state["interview_history"]

    history.append(
        {
            "question": state["current_question"],
            "answer": state["candidate_answer"],
            "score": state["score"]
        }
    )

    state["interview_history"] = history

    state["question_count"] += 1

    return state

def interview_router(state: InterviewState):

    if state["question_count"] >= state["max_questions"]:

        return "end"

    return "continue"

graph = StateGraph(InterviewState)

graph.add_node("load_resume", load_resume)
graph.add_node("create_vectorstore", create_vectorstore_node)
graph.add_node("load_jd", load_jd_node)
graph.add_node("analyze_resume", analyze_resume_node)
graph.add_node("generate_question", generate_question_node)

graph.add_edge(START, "load_resume")
graph.add_edge("load_resume", "create_vectorstore")
graph.add_edge("create_vectorstore", "load_jd")
graph.add_edge("load_jd", "analyze_resume")
graph.add_edge("analyze_resume", END)

initial_graph = graph.compile()

interview = StateGraph(InterviewState)

interview.add_node("generate_question", generate_question_node)

interview.add_edge(START, "generate_question")

interview.add_edge("generate_question", END)

interview_graph = interview.compile()