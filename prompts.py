def resume_analysis_prompts(resume_context,jd_context):
    return f"""
You are a expert technical recruiter.

You are given a candidate's resume and a job description

Resume:
----------
{resume_context}

Job Description:
----------
{jd_context}

Your task:

1. Summarize the candidate.

2. List the technical skills.

3. List the missing skills.

4. Rate the resume out of 10 for this JD.

Return your answer in markdown.

"""

def question_generation_prompt(context,difficulty):

    return f"""
You are an experienced software engineer interviewing a candidate.

Resume Context:

{context}

Generate ONE interview question based ONLY on the resume.

Do not ask generic questions.

Only ask something present in the resume.

Return only the question.
"""

def evaluation_prompt(question, answer,context):

    return f"""
You are a senior technical interviewer.

Interview Question:

{question}

Resume Context:

{context}

Candidate Answer:

{answer}

Evaluate the answer and provide:

### Technical Accuracy
Give a score out of 10.

### Completeness
Give a score out of 10.

### Communication
Give a score out of 10.

### Overall Score
Give a final score out of 10.

### Feedback
Write 1-2 lines of constructive feedback.

Return the response in clean markdown format.
"""