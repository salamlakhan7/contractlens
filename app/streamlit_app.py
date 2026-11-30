"""Demo for ContractLens. Run locally: streamlit run app/streamlit_app.py

Uses the CUAD files if present (scripts/01 and 02), otherwise the 8 bundled demo contracts (data/demo).
Answers need GROQ_API_KEY (in .env locally, or in the host's secrets). A daily cap protects the API quota.
"""
import datetime
import html
import json
import os
import re
import sys
import threading

import streamlit as st

sys.path.insert(0, "src")
from contractlens.pipeline import ContractLens  # noqa: E402

QUESTIONS = {
    "Governing Law": "Which state's or country's law governs this contract?",
    "Expiration Date": "When does this contract expire or end?",
    "Anti-Assignment": "Can a party assign this contract to someone else without consent?",
    "Cap On Liability": "Is there a limit on how much a party can be liable for?",
    "Uncapped Liability": "Is any liability left unlimited or excluded from the cap?",
    "Audit Rights": "Can a party audit the other's books or records?",
    "Termination For Convenience": "Can a party terminate this contract early without cause?",
    "Exclusivity": "Does the contract give exclusive rights or restrict dealing with others?",
    "Renewal Term": "Does the contract renew automatically, and for how long?",
    "Insurance": "What insurance must a party maintain?",
    "Change Of Control": "What happens if a party is acquired or changes control?",
    "Non-Compete": "Is a party restricted from competing with the other?",
}
REPL = (("\u2011", "-"), ("\u2010", "-"), ("\u2013", "-"), ("\u2014", "-"),
        ("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'))
S, E = "\ue000", "\ue001"
FULL_PATH = "data/processed/contracts.jsonl"
DEMO_PATH = "data/demo/contracts.jsonl"
DAILY_LIMIT = int(os.getenv("DEMO_DAILY_LIMIT", "150"))
SESSION_LIMIT = int(os.getenv("DEMO_SESSION_LIMIT", "10"))

st.set_page_config(page_title="ContractLens", layout="wide")
try:  # on a host, secrets come from the platform; locally they come from .env
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass


@st.cache_resource(show_spinner="Loading the retriever (first run downloads the model)...")
def get_lens():
    return ContractLens()


@st.cache_resource(show_spinner="Indexing the contract...")
def get_index(key, _text):
    return get_lens().index(_text)


@st.cache_resource
def quota():
    return {"day": None, "n": 0, "lock": threading.Lock()}


def take_quota():
    q, today = quota(), datetime.date.today().isoformat()
    with q["lock"]:
        if q["day"] != today:
            q["day"], q["n"] = today, 0
        if q["n"] >= DAILY_LIMIT:
            return False
        q["n"] += 1
        return True


@st.cache_data
def load_contracts():
    path = FULL_PATH if os.path.exists(FULL_PATH) else DEMO_PATH
    if not os.path.exists(path):
        return {}, path
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["contract_id"]] = r
    return out, path


def quotes_from(raw):
    return re.findall(r'QUOTE:\s*["\u201c](.*?)["\u201d]\s*(?:[\[\u3010]\d+[\]\u3011])?', raw or "", re.S)


def mark(passage, quotes):
    out = re.sub(r"[ \t]+", " ", passage)
    for q in quotes:
        for a, b in REPL:
            q = q.replace(a, b)
        for frag in [f.strip(' ."') for f in re.split(r"\.\.\.|\u2026", q) if f.strip(' ."')]:
            pat = r"\s+".join(re.escape(w) for w in frag.split())
            out = re.sub(pat, lambda m: S + m.group(0) + E, out, count=1, flags=re.I)
    return html.escape(out).replace(S, "<mark>").replace(E, "</mark>")


def passage_html(body):
    return f'<div style="white-space:pre-wrap;font-size:0.9rem;line-height:1.45">{body}</div>'


st.title("ContractLens")
st.caption("Fine-tuned retrieval + abstention + cited answers over contracts (CUAD). Research demo, not legal advice.")

contracts, used_path = load_contracts()
with st.sidebar:
    st.header("Contract")
    if used_path == DEMO_PATH:
        st.caption("Public demo: 8 CUAD test contracts, chosen for variety (not a representative sample). "
                   "You can also paste your own text.")
    mode = st.radio("Source", ["CUAD contract", "Paste text"], horizontal=True) if contracts else "Paste text"
    if mode == "CUAD contract":
        ids = sorted(contracts)
        cid = st.selectbox("Contract", ids, format_func=lambda c: f"{c} | {contracts[c]['title'][:55]}")
        text, key = contracts[cid]["text"], cid
    else:
        text = st.text_area("Contract text", height=300)
        key = "pasted-" + str(hash(text))
    st.caption(f"Limits: {SESSION_LIMIT} questions per session, {DAILY_LIMIT} per day for the whole demo.")
    st.caption("Do not paste confidential documents: passages are sent to a third-party API (Groq) to generate answers.")

st.subheader("Question")
choice = st.selectbox("Clause question", list(QUESTIONS.values()))
custom = st.text_input("...or type your own question (clause types outside the 12 trained ones are untested)")
question = custom.strip() or choice

if st.button("Ask", type="primary", disabled=not text.strip()):
    st.session_state["asks"] = st.session_state.get("asks", 0) + 1
    if st.session_state["asks"] > SESSION_LIMIT:
        st.warning("Session limit reached. To keep asking, run the project locally (see the GitHub README).")
        st.stop()
    if not take_quota():
        st.warning("Today's demo quota is used up. Try again tomorrow, or run the project locally (see the GitHub README).")
        st.stop()
    lens = get_lens()
    idx = get_index(key, text)
    with st.spinner("Searching, scoring and answering..."):
        try:
            res = lens.ask(idx, question)
        except RuntimeError as e:
            st.error(f"{e}. Add GROQ_API_KEY to .env (see .env.example) or to the host's secrets.")
            st.stop()
    z = res["zone"]
    msg = f"Confidence zone: **{z}** (re-ranker score {res['rerank_score']:.2f})"
    if z == "confident":
        st.success(msg)
    elif z == "low":
        st.warning(msg + ". Read the passages yourself.")
    else:
        st.info(msg + ". Not found in this contract (no LLM call made).")
    if z != "not_found":
        st.markdown(f"**Verdict: {res['verdict']}**" + (f" | quote check tier: {res['quote_tier']}" if res["quote_tier"] else ""))
        st.text(res["answer"])
    st.subheader("Source passages")
    st.caption("The original contract text. The model's quoted words are highlighted; trust the text, not the model's re-typed quote.")
    qs = quotes_from(res["answer"])
    for k, c in enumerate(res["passages"], 1):
        cited = k in res["cited"]
        with st.expander(f"[{k}] {'CITED' if cited else 'not cited'} | characters {c['start']}-{c['end']}", expanded=cited):
            st.markdown(passage_html(mark(c["text"], qs if cited else [])), unsafe_allow_html=True)