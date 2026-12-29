"""The web page. Start it with: bash start.sh"""
import html
import re

import streamlit as st

from agent import ask_agent
from get_documents import SOURCES, get_all
from rag import DailyLimit, Gemini, Library, ask, load_passages

QUESTIONS_PER_VISIT = 15   # keeps one visitor from using up the free daily limit
EXAMPLES = ["What was the marble plan used for?", "How much of the original plan survives?",
            "How do researchers match broken fragments?", "How much did the complete plan weigh?"]
METHOD_NAMES = {"both": "Both", "keyword": "Keyword", "meaning": "Meaning", "agent": "Agent"}
COST = {"agent": 3}        # Agent mode sends about three requests for each question, the others one

st.set_page_config(page_title="Forma Urbis assistant", page_icon="🏛️")


@st.cache_resource(show_spinner="Getting the documents ready. The first time takes a few minutes.")
def load_library():
    problems = get_all()
    library = Library(load_passages(), Gemini())
    library.prepare()
    return library, problems


@st.cache_data(show_spinner="Searching the documents...", max_entries=500)
def cached_ask(question, method):
    library = load_library()[0]
    return ask_agent(library, question) if method == "agent" else ask(library, question, method)


st.title("Forma Urbis assistant")
st.write("Ask about the Forma Urbis Romae, a giant marble map of Rome carved around 203 to 211 CE. "
         "Answers come only from nine published sources, and the assistant says so when they don't cover something.")

try:
    library, problems = load_library()
except Exception as error:
    st.error(f"The assistant couldn't start. {str(error)[:300]}")
    st.stop()

with st.sidebar:
    method = st.radio("Search by", list(METHOD_NAMES), format_func=METHOD_NAMES.get,
                      help="Keyword looks for the same words. Meaning looks for similar ideas. Both combines them. "
                           "Agent lets Gemini decide what to search for, and search again if it needs to.")
    st.subheader("Sources")
    for source in SOURCES:
        missing = " (unavailable right now)" if source["id"] in problems else ""
        st.markdown(f"[{source['name']}]({source['url'].replace('(', '%28').replace(')', '%29')}){missing}")


def use_example():
    st.session_state.question = st.session_state.example or ""


def clear_example():
    st.session_state.example = None


def preview(text):
    """The first 40 words, with LibreTexts' leftover figure codes turned into plain numbers."""
    text = re.sub(r"\\\(\\PageIndex\{(\d+)\}\\\)", r"\1", text)
    return html.escape(" ".join(text.split()[:40])) + "..."


question = st.text_input("Your question", key="question", max_chars=300, on_change=clear_example)
st.pills("Examples", EXAMPLES, key="example", on_change=use_example)

if question.strip():
    asked = st.session_state.setdefault("asked", set())
    asked.add((question.strip(), method))
    if sum(COST.get(used, 1) for _, used in asked) > QUESTIONS_PER_VISIT:
        st.warning("You've reached the question limit for this visit. Thanks for trying it out.")
        st.stop()
    try:
        result = cached_ask(question.strip(), method)
    except DailyLimit as error:
        st.warning(str(error))
        st.stop()
    except Exception:
        st.error("Gemini didn't respond. Wait a minute, then try again.")
        st.stop()

    if result["can_answer"]:
        st.success(result["answer"])
    else:
        st.info(result["answer"])
    if result.get("steps"):
        with st.expander("What the agent did"):
            for step in result["steps"]:
                st.text(step)
    if result["used"]:
        st.subheader("Where this comes from")
    for passage in result["used"]:
        link = passage["url"].replace("(", "%28").replace(")", "%29")
        st.markdown(f"**[{passage['title']}]({link})**, {passage['where']}  \n{passage['credit']}")
        st.caption(preview(passage["text"]))
