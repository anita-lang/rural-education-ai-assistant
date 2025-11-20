import streamlit as st
from dotenv import load_dotenv
import os
import time

# CrewAI imports
from crewai import Agent, LLM

# Defensive import for provider ServerError (may not be installed in lint env)
try:
    from google.genai.errors import ServerError
except Exception:
    ServerError = Exception

# Load environment
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("MODEL", "gemini/gemini-2.5-flash")

# Defer LLM/Agent creation until needed (avoid provider calls at import/startup)
llm = None
education_agent = None

# Streamlit page config and simple CSS to make UI more attractive
st.set_page_config(page_title="EduAgent — AI Tutor", page_icon="📚", layout="wide")
_CSS = """
<style>
/* Page background & fonts */
html, body { background-color: #f7fafc; }
.stApp { font-family: 'Segoe UI', Roboto, -apple-system, 'Helvetica Neue', Arial; }
.card { background: white; border-radius: 8px; padding: 16px; box-shadow: 0 1px 6px rgba(16,24,40,0.06); }
.muted { color: #6b7280; }
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)

# Sidebar: settings and quick info
with st.sidebar:
    st.header("Settings")
    st.markdown("**Model:**")
    model_name = st.text_input("Model", value=model_name)
    st.markdown("---")
    st.markdown("**Usage tips**")
    st.write("Keep questions concise. Shorter prompts often respond faster.")
    if api_key:
        st.success("API key configured")
    else:
        st.warning("No `GEMINI_API_KEY` found — set it in `.env` for live responses")

# Main layout: two columns — input on left, answer on right
left_col, right_col = st.columns([1, 1.6])

with left_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("# Ask EduAgent")
    grade = st.selectbox("Select Grade", [1,2,3,4,5,6,7,8,9,10,11,12], key="grade_select")
    subject = st.selectbox("Subject", ["Math", "Science", "English", "Social Studies"], key="subject_select")

    # Examples quick-fill
    st.markdown("**Examples:**")
    ex1, ex2, ex3 = st.columns(3)
    if ex1.button("Fractions (Grade 5)", key="ex1"):
        st.session_state['question'] = "How do you add fractions with different denominators?"
    if ex2.button("Photosynthesis (Grade 8)", key="ex2"):
        st.session_state['question'] = "What is photosynthesis and why is it important?"
    if ex3.button("Essay tips (Grade 10)", key="ex3"):
        st.session_state['question'] = "How can I write a good introduction for an essay?"

    # Use a form to avoid rerun on every widget change
    with st.form(key="question_form"):
        question = st.text_area("Ask your question:", value=st.session_state.get('question', ''), height=140, key="question_input")
        submitted = st.form_submit_button("Get Answer")
    st.markdown('</div>', unsafe_allow_html=True)

    # Small note and clear-history
    if st.button("Clear history"):
        st.session_state['history'] = []

    # Keep history in session
    st.session_state.setdefault('history', [])

    # Offer a short sample prompt the user can copy
    st.markdown("---")
    st.markdown("Need inspiration? Try: *Explain Pythagoras theorem for Grade 8 with an example.*")

# Handler: when the user submits a question
if submitted and question:
    # Create LLM and Agent lazily to avoid startup API calls
    try:
        if llm is None:
            llm = LLM(model=model_name, api_key=api_key, temperature=0.7)
        if education_agent is None:
            education_agent = Agent(
                role="Rural Education Tutor",
                goal="Help rural students by explaining school topics and giving study advice",
                backstory="You are a friendly tutor who explains concepts simply, gives examples and practices.",
                llm=llm,
                verbose=False,
            )
    except Exception as e:
        with right_col:
            st.error(f"Failed to initialize AI client: {e}")
        education_agent = None

    prompt = (
        f"Student is in grade {grade} and asks a question about {subject}:\n"
        f"QUESTION: {question}\n"
        "Explain in a simple way, give examples, and provide a short practice exercise."
    )

    max_retries = 5
    base_delay = 1.0
    result = None
    for attempt in range(1, max_retries + 1):
        try:
            # show spinner inside Streamlit so user sees progress
            with right_col:
                with st.spinner(f"Thinking... (attempt {attempt}/{max_retries})"):
                    result = education_agent.kickoff(prompt)
            break
        except Exception as e:
            # Try to detect overloaded/model-unavailable errors from provider
            msg = str(e).lower()
            is_overloaded = (
                "model is overloaded" in msg
                or "503" in msg
                or "unavailable" in msg
            )
            if not is_overloaded:
                # Not a transient overload — surface the error
                with right_col:
                    st.error(f"Error from AI service: {e}")
                result = None
                break
            if attempt == max_retries:
                result = None
                with right_col:
                    st.error("The AI service is temporarily overloaded. Please try again in a few moments.")
                break
            delay = base_delay * (2 ** (attempt - 1))
            with right_col:
                st.warning(f"AI service busy — retrying in {int(delay)}s (attempt {attempt}/{max_retries})...")
            time.sleep(delay)

    if result is None:
        answer = "Sorry — the AI service is unavailable right now. Try again later."
    else:
        if hasattr(result, "raw"):
            answer = result.raw
        else:
            answer = str(result)

    # Save to session history (for quick review)
    hist = st.session_state.get('history', [])
    hist.insert(0, {"question": question, "answer": answer})
    st.session_state['history'] = hist[:50]

    with right_col:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Answer from EduAgent 📘")
        st.markdown(f"<div class='muted'>Grade {grade} — {subject}</div>", unsafe_allow_html=True)
        st.write(answer)
        # Provide download option
        st.download_button("Download answer", data=answer, file_name="eduagent_answer.txt")
        st.markdown('</div>', unsafe_allow_html=True)

        # Show history below
        with st.expander("Past Q&A (session)"):
            for i, item in enumerate(st.session_state.get('history', [])):
                st.markdown(f"**Q{i+1}:** {item['question']}")
                st.info(item['answer'])
