import html
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import streamlit as st

logger = logging.getLogger("shopease.app")


# ==========================================
# 1. PAGE SETUP
# ==========================================

st.set_page_config(
    page_title="ShopEase AI Support",
    page_icon="🛍️",
    layout="centered",
    initial_sidebar_state="expanded",
)

USER_AVATAR = "🙂"
ASSISTANT_AVATAR = "🛍️"

# Topic cards on the welcome screen
TOPICS = [
    {
        "icon": "📦",
        "title": "Track an order",
        "text": "Where it is and when it arrives",
        "question": "How can I track my order?",
    },
    {
        "icon": "↩️",
        "title": "Return an item",
        "text": "Eligibility, pickup and timelines",
        "question": "What is the return policy?",
    },
    {
        "icon": "💸",
        "title": "Get a refund",
        "text": "How long it takes, where it goes",
        "question": "How long does a refund take?",
    },
    {
        "icon": "❌",
        "title": "Cancel an order",
        "text": "Before or after it ships",
        "question": "Can I cancel an order after it has shipped?",
    },
    {
        "icon": "💳",
        "title": "Payments",
        "text": "COD, cards, UPI and wallets",
        "question": "Is Cash on Delivery available?",
    },
    {
        "icon": "🔐",
        "title": "My account",
        "text": "Login, password and security",
        "question": "How do I reset my password?",
    },
]

EXAMPLE_QUESTIONS = {
    "📦 Orders & delivery": [
        "How can I track my order?",
        "My order is delayed. What should I do?",
    ],
    "↩️ Returns & refunds": [
        "What is the return policy?",
        "How long does a refund take?",
    ],
    "❌ Cancellations": [
        "Can I cancel an order after it has shipped?",
    ],
    "💳 Payments & account": [
        "Is Cash on Delivery available?",
        "How do I reset my password?",
    ],
}

# Suggested next questions, picked by the topic of the top source
FOLLOW_UPS = {
    "return": [
        "Which items can't be returned?",
        "How do I request a return?",
        "How long does a refund take?",
    ],
    "refund": [
        "Where will my refund be credited?",
        "My refund hasn't arrived. What should I do?",
        "What is the return policy?",
    ],
    "cancel": [
        "Will I get a refund if I cancel?",
        "Can I cancel a Cash on Delivery order?",
        "What is the return policy?",
    ],
    "deliver": [
        "My order is delayed. What should I do?",
        "Can I change my delivery address?",
        "Can I cancel an order after it has shipped?",
    ],
    "order": [
        "How can I track my order?",
        "My order is delayed. What should I do?",
        "Can I cancel my order?",
    ],
    "payment": [
        "Is Cash on Delivery available?",
        "My payment failed but money was deducted.",
        "Is it safe to save my card?",
    ],
    "account": [
        "How do I reset my password?",
        "How do I update my phone number?",
        "Do you ever ask for my OTP?",
    ],
}

DEFAULT_FOLLOW_UPS = [
    "How can I track my order?",
    "What is the return policy?",
    "How do I contact a human?",
]

# Shown one by one while the answer is being prepared
THINKING_STEPS = [
    (0.0, "🧠", "Understanding your question"),
    (0.5, "🔎", "Searching the knowledge base"),
    (1.1, "⚖️", "Ranking the best sections"),
    (1.7, "✍️", "Writing your answer"),
]


# ==========================================
# 2. STYLES
# ==========================================

st.markdown(
    """
    <style>
    :root {
        --se-orange: #E8590C;
        --se-amber: #F59F00;
        --se-ink: #1F2937;
        --se-muted: #6B7280;
        --se-soft: #FFF4EC;
        --se-line: #F1E3D8;
    }

    .block-container { padding-top: 3.2rem; padding-bottom: 7rem; }

    /* ---------- Animations ---------- */
    @keyframes se-gradient {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes se-float {
        0%   { transform: translateY(0) rotate(0deg); opacity: 0; }
        15%  { opacity: 0.35; }
        85%  { opacity: 0.35; }
        100% { transform: translateY(-140px) rotate(25deg); opacity: 0; }
    }
    @keyframes se-pulse {
        0%   { box-shadow: 0 0 0 0 rgba(140, 233, 154, 0.8); }
        70%  { box-shadow: 0 0 0 8px rgba(140, 233, 154, 0); }
        100% { box-shadow: 0 0 0 0 rgba(140, 233, 154, 0); }
    }
    @keyframes se-ticker {
        0%, 20%   { transform: translateY(0); }
        25%, 45%  { transform: translateY(-1.3em); }
        50%, 70%  { transform: translateY(-2.6em); }
        75%, 95%  { transform: translateY(-3.9em); }
        100%      { transform: translateY(-5.2em); }
    }
    @keyframes se-rise {
        from { opacity: 0; transform: translateY(14px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes se-fill {
        from { width: 0; }
        to   { width: var(--w); }
    }
    @keyframes se-wave {
        0%, 60%, 100% { transform: translateY(0); }
        30%           { transform: translateY(-4px); }
    }

    /* ---------- Hero header ---------- */
    .se-hero {
        position: relative; overflow: hidden;
        padding: 1.4rem 1.5rem 1.2rem; margin-bottom: 1.1rem;
        border-radius: 20px; color: #FFFFFF;
        background: linear-gradient(120deg,
            #E8590C, #F76707, #F59F00, #FF922B, #E8590C);
        background-size: 300% 300%;
        animation: se-gradient 12s ease infinite;
        box-shadow: 0 10px 30px rgba(232, 89, 12, 0.28);
    }
    .se-hero-row { position: relative; z-index: 1;
        display: flex; align-items: center; gap: 1rem; }
    .se-logo {
        font-size: 2.1rem; line-height: 1;
        background: rgba(255,255,255,0.22);
        border: 1px solid rgba(255,255,255,0.35);
        border-radius: 16px; padding: 0.55rem 0.6rem;
        backdrop-filter: blur(4px);
    }
    .se-hero h1 {
        font-size: 1.55rem; margin: 0; padding: 0;
        color: #FFFFFF; font-weight: 800; letter-spacing: -0.01em;
    }
    .se-ticker-line { display: flex; gap: 0.35rem;
        font-size: 0.95rem; opacity: 0.95; }
    .se-ticker { display: inline-block; height: 1.3em;
        overflow: hidden; vertical-align: bottom; }
    .se-ticker span { display: block; height: 1.3em; font-weight: 700;
        animation: se-ticker 10s cubic-bezier(.7,0,.3,1) infinite; }
    .se-status {
        margin-left: auto; font-size: 0.78rem; white-space: nowrap;
        background: rgba(255,255,255,0.22);
        padding: 0.3rem 0.7rem; border-radius: 999px;
        display: flex; align-items: center; gap: 0.45rem;
    }
    .se-dot { width: 8px; height: 8px; border-radius: 50%;
        background: #8CE99A; animation: se-pulse 2s infinite; }
    .se-stats { position: relative; z-index: 1;
        display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.9rem; }
    .se-stat {
        font-size: 0.78rem; padding: 0.25rem 0.65rem;
        border-radius: 999px; background: rgba(255,255,255,0.18);
        border: 1px solid rgba(255,255,255,0.25);
    }
    .se-stat b { font-weight: 800; }
    .se-bubble { position: absolute; bottom: -30px; font-size: 1.4rem;
        animation: se-float linear infinite; z-index: 0; }

    /* ---------- Welcome topic cards ---------- */
    .se-intro { animation: se-rise 0.5s ease both; margin: 0.2rem 0 0.8rem; }
    .se-intro h3 { margin: 0 0 0.15rem; font-size: 1.2rem; color: var(--se-ink); }
    .se-intro p { margin: 0; color: var(--se-muted); font-size: 0.92rem; }

    div[class*="st-key-topic_"] {
        border: 1px solid var(--se-line); border-radius: 16px;
        padding: 0.85rem 0.9rem 0.6rem; background: #FFFFFF;
        transition: transform .18s ease, box-shadow .18s ease,
                    border-color .18s ease;
        animation: se-rise 0.5s ease both;
    }
    div[class*="st-key-topic_"]:hover {
        transform: translateY(-4px);
        border-color: #FFC9A8;
        box-shadow: 0 10px 24px rgba(232, 89, 12, 0.14);
    }
    .st-key-topic_0 { animation-delay: .05s !important; }
    .st-key-topic_1 { animation-delay: .10s !important; }
    .st-key-topic_2 { animation-delay: .15s !important; }
    .st-key-topic_3 { animation-delay: .20s !important; }
    .st-key-topic_4 { animation-delay: .25s !important; }
    .st-key-topic_5 { animation-delay: .30s !important; }
    .se-topic-icon {
        font-size: 1.35rem; width: 2.4rem; height: 2.4rem;
        display: flex; align-items: center; justify-content: center;
        border-radius: 12px; background: var(--se-soft);
        margin-bottom: 0.5rem;
    }
    .se-topic-title { font-weight: 700; color: var(--se-ink); font-size: 0.95rem; }
    .se-topic-text { color: var(--se-muted); font-size: 0.8rem; min-height: 2.3em; }
    div[class*="st-key-topic_"] .stButton button {
        border: none; background: transparent; color: var(--se-orange);
        padding: 0; min-height: 0; font-weight: 600; font-size: 0.85rem;
        justify-content: flex-start;
    }
    div[class*="st-key-topic_"] .stButton button:hover {
        color: #C2410C; background: transparent;
    }

    /* ---------- Chat messages ---------- */
    div[data-testid="stChatMessage"] { animation: se-rise 0.35s ease both; }
    .se-meta { display: flex; gap: 0.4rem; flex-wrap: wrap;
        align-items: center; margin: 0.35rem 0 0.2rem; }
    .se-chip {
        font-size: 0.72rem; font-weight: 600; white-space: nowrap;
        padding: 0.15rem 0.55rem; border-radius: 999px;
        background: #F1F3F5; color: #495057;
    }
    .se-chip.answer   { background: #FFE8D9; color: #C2410C; }
    .se-chip.smalltalk{ background: #E7F5FF; color: #1971C2; }
    .se-chip.fallback { background: #FFF3BF; color: #A16207; }
    .se-chip.error    { background: #FFE3E3; color: #C92A2A; }
    .se-time { font-size: 0.72rem; color: #9CA3AF; }

    /* ---------- Thinking steps ---------- */
    .se-step { display: flex; align-items: center; gap: 0.5rem;
        font-size: 0.88rem; color: var(--se-muted);
        animation: se-rise 0.3s ease both; margin: 0.15rem 0; }
    .se-step.done { color: #2B8A3E; }
    .se-step.now  { color: var(--se-ink); font-weight: 600; }
    .se-typing span {
        display: inline-block; width: 5px; height: 5px; margin: 0 1px;
        border-radius: 50%; background: var(--se-orange);
        animation: se-wave 1s infinite;
    }
    .se-typing span:nth-child(2) { animation-delay: .15s; }
    .se-typing span:nth-child(3) { animation-delay: .3s; }

    /* ---------- Source cards ---------- */
    .se-source {
        border: 1px solid var(--se-line); border-radius: 12px;
        padding: 0.65rem 0.85rem 0.55rem; margin-bottom: 0.6rem;
        background: #FFFAF6; animation: se-rise 0.4s ease both;
        transition: border-color .15s ease, box-shadow .15s ease;
    }
    .se-source:hover { border-color: #FFC9A8;
        box-shadow: 0 6px 16px rgba(232, 89, 12, 0.10); }
    .se-source-top { display: flex; align-items: center; gap: 0.6rem; }
    .se-rank {
        flex: none; width: 1.5rem; height: 1.5rem; border-radius: 50%;
        background: var(--se-orange); color: #FFFFFF;
        font-size: 0.75rem; font-weight: 700;
        display: flex; align-items: center; justify-content: center;
    }
    .se-source-title { font-weight: 650; font-size: 0.92rem; flex: 1; }
    .se-score { font-size: 0.75rem; font-weight: 700; color: var(--se-orange); }
    .se-source-parent { color: var(--se-muted); font-size: 0.78rem;
        margin: 0.15rem 0 0.4rem 2.1rem; }
    .se-bar { height: 6px; border-radius: 999px; background: #F8E6D9;
        margin-left: 2.1rem; overflow: hidden; }
    .se-bar div { height: 100%; border-radius: 999px; width: var(--w);
        background: linear-gradient(90deg, #F59F00, #E8590C);
        animation: se-fill 0.9s cubic-bezier(.2,.8,.2,1) both; }
    .se-found { display: inline-flex; gap: 0.3rem; margin-left: 0.4rem; }
    .se-found span { font-size: 0.7rem; padding: 0.05rem 0.45rem;
        border-radius: 999px; background: #FFFFFF;
        border: 1px solid var(--se-line); color: #7C2D12; }
    .se-source details { margin: 0.45rem 0 0 2.1rem; font-size: 0.85rem; }
    .se-source summary { cursor: pointer; color: var(--se-orange);
        font-weight: 600; font-size: 0.8rem; }
    .se-source pre {
        white-space: pre-wrap; font-family: inherit;
        font-size: 0.83rem; color: #374151;
        background: transparent; margin: 0.4rem 0 0 0;
    }

    /* ---------- Follow-up chips ---------- */
    .se-next { font-size: 0.78rem; color: var(--se-muted);
        font-weight: 600; margin: 0.6rem 0 0.25rem; }
    div[class*="st-key-followups_"] .stButton button {
        border-radius: 999px; border: 1px solid #FFC9A8;
        background: #FFFFFF; color: #C2410C; font-size: 0.82rem;
        padding: 0.2rem 0.8rem; min-height: 0;
        transition: all .15s ease;
    }
    div[class*="st-key-followups_"] .stButton button:hover {
        background: var(--se-orange); color: #FFFFFF;
        border-color: var(--se-orange); transform: translateY(-2px);
    }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] .stButton button {
        width: 100%; text-align: left; justify-content: flex-start;
    }
    section[data-testid="stSidebar"] div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid var(--se-line);
        border-radius: 12px; padding: 0.45rem 0.6rem;
    }
    section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {
        font-size: 1.25rem; color: var(--se-orange);
    }
    .se-side-note { font-size: 0.8rem; color: var(--se-muted); }

    /* Chat input glow */
    div[data-testid="stChatInput"] > div {
        transition: box-shadow .2s ease;
    }
    div[data-testid="stChatInput"]:focus-within > div {
        box-shadow: 0 0 0 3px rgba(232, 89, 12, 0.18);
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 3. BACKEND LOADING (once per server)
# ==========================================

@st.cache_resource(show_spinner=False)
def load_backend():
    """Import the RAG chain once. This loads the embedding model
    and opens Chroma, which takes a few seconds on first run."""
    from src.rag_chain import ask_question, warm_up
    # Build the keyword index and load the reranker now, so the
    # first question isn't slow
    warm_up()
    return ask_question


@st.cache_resource(show_spinner=False)
def get_executor():
    # Runs ask_question in the background so the progress
    # steps can animate while it works
    return ThreadPoolExecutor(max_workers=4)


# ==========================================
# 4. SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "show_sources" not in st.session_state:
    st.session_state.show_sources = True

if "typing_effect" not in st.session_state:
    st.session_state.typing_effect = True

# Advanced retrieval switches (all on by default)
RETRIEVAL_OPTIONS = {
    "hybrid": "Hybrid search (keywords + meaning)",
    "rerank": "Rerank results (cross-encoder)",
    "multi_query": "Search several phrasings",
    "context_headers": "Label chunks with section path",
}

for option in RETRIEVAL_OPTIONS:
    if f"opt_{option}" not in st.session_state:
        st.session_state[f"opt_{option}"] = True


def retrieval_options():
    return {
        option: bool(st.session_state[f"opt_{option}"])
        for option in RETRIEVAL_OPTIONS
    }


def queue_question(question):
    st.session_state.pending_question = question


def clear_chat():
    st.session_state.messages = []
    st.session_state.pending_question = None
    st.toast("Started a new chat", icon="✨")


def session_stats():
    answers = [
        m for m in st.session_state.messages
        if m["role"] == "assistant" and not m.get("error")
    ]
    timings = [m["seconds"] for m in answers if m.get("seconds")]
    rated = [m["feedback"] for m in answers if m.get("feedback")]
    questions = sum(
        1 for m in st.session_state.messages if m["role"] == "user"
    )
    sources = sum(len(m.get("sources") or []) for m in answers)
    return {
        "questions": questions,
        "avg_seconds": (sum(timings) / len(timings)) if timings else None,
        "helpful": (
            rated.count("up") / len(rated) if rated else None
        ),
        "sources": sources,
    }


def transcript_markdown():
    lines = ["# ShopEase support chat", ""]
    for m in st.session_state.messages:
        who = "You" if m["role"] == "user" else "ShopEase assistant"
        stamp = m.get("time", "")
        lines.append(f"**{who}** {stamp}".rstrip())
        lines.append("")
        lines.append(m["content"])
        sources = m.get("sources") or []
        if sources:
            lines.append("")
            lines.append(
                "_Sources: "
                + "; ".join(str(s.get("section", "")) for s in sources)
                + "_"
            )
        lines.append("")
    return "\n".join(lines)


# ==========================================
# 5. RENDERING HELPERS
# ==========================================

def strip_heading(text):
    """Drop the leading Markdown heading lines from a chunk,
    since the section title is already shown on the card."""
    lines = str(text).strip().splitlines()
    while lines and (lines[0].startswith("#") or not lines[0].strip()):
        lines.pop(0)
    return "\n".join(lines)


FOUND_BY_LABELS = {
    "keyword": "🔤 keyword",
    "vector": "🧭 meaning",
}


def score_percent(score):
    """Relevance shown as a 0-100 bar. On-topic chunks score
    roughly 0.25 to 0.75, so stretch that range for display."""
    try:
        score = float(score)
    except (TypeError, ValueError):
        return None
    return max(8, min(100, round((score - 0.1) / 0.7 * 100)))


def render_meta(message):
    kind = message.get("response_type")
    sources = message.get("sources") or []
    seconds = message.get("seconds")

    if message.get("error"):
        chip = '<span class="se-chip error">⚠️ Not answered</span>'
    elif kind == "small_talk":
        chip = '<span class="se-chip smalltalk">💬 Quick reply</span>'
    elif kind == "fallback":
        chip = '<span class="se-chip fallback">🧭 Needs more detail</span>'
    elif sources:
        chip = (
            f'<span class="se-chip answer">📚 From {len(sources)} '
            f'section{"s" if len(sources) != 1 else ""}</span>'
        )
    else:
        chip = ""

    timing = (
        f'<span class="se-chip">⚡ {seconds:.1f} s</span>'
        if seconds else ""
    )
    stamp = html.escape(message.get("time", ""))
    st.markdown(
        f'<div class="se-meta">{chip}{timing}'
        f'<span class="se-time">{stamp}</span></div>',
        unsafe_allow_html=True,
    )


def render_sources(sources, retrieval=None):
    if not sources or not st.session_state.show_sources:
        return

    with st.expander(f"📚 Sources used ({len(sources)})"):
        if retrieval:
            techniques = ", ".join(retrieval.get("techniques") or [])
            queries = retrieval.get("queries") or []
            details = []
            if techniques:
                details.append(f"Retrieval: {techniques}")
            if len(queries) > 1:
                details.append(
                    "Searched for: "
                    + " · ".join(f"“{q}”" for q in queries)
                )
            if details:
                st.caption("  \n".join(details))

        for rank, source in enumerate(sources, start=1):
            title = html.escape(str(source.get("section", "Section")))
            parent = html.escape(str(source.get("parent_section", "")))
            content = html.escape(strip_heading(source.get("content", "")))
            percent = score_percent(source.get("relevance_score"))
            found = "".join(
                f"<span>{FOUND_BY_LABELS[f]}</span>"
                for f in (source.get("found_by") or [])
                if f in FOUND_BY_LABELS
            )
            score_html = (
                f'<span class="se-score">{percent}% match</span>'
                if percent is not None else ""
            )
            bar_html = (
                f'<div class="se-bar"><div style="--w:{percent}%">'
                "</div></div>"
                if percent is not None else ""
            )
            delay = f"animation-delay:{(rank - 1) * 0.08:.2f}s"

            st.markdown(
                f"""
                <div class="se-source" style="{delay}">
                  <div class="se-source-top">
                    <span class="se-rank">{rank}</span>
                    <span class="se-source-title">{title}</span>
                    {score_html}
                  </div>
                  <div class="se-source-parent">{parent}
                    <span class="se-found">{found}</span></div>
                  {bar_html}
                  <details>
                    <summary>Show excerpt</summary>
                    <pre>{content}</pre>
                  </details>
                </div>
                """,
                unsafe_allow_html=True,
            )


def pick_follow_ups(message):
    """Up to 3 next questions, based on the top source's topic,
    leaving out anything already asked."""
    asked = {
        m["content"].strip().lower()
        for m in st.session_state.messages if m["role"] == "user"
    }
    sources = message.get("sources") or []
    pool = []
    if sources:
        topic = " ".join(
            str(sources[0].get(k, ""))
            for k in ("section", "parent_section")
        ).lower()
        for keyword, questions in FOLLOW_UPS.items():
            if keyword in topic:
                pool.extend(questions)
    pool.extend(DEFAULT_FOLLOW_UPS)

    picks = []
    for q in pool:
        if q.lower() not in asked and q not in picks:
            picks.append(q)
    return picks[:3]


def render_follow_ups(index):
    message = st.session_state.messages[index]
    if message.get("error") or message.get("response_type") == "small_talk":
        return
    picks = message.setdefault("follow_ups", pick_follow_ups(message))
    if not picks:
        return
    st.markdown('<div class="se-next">Ask next</div>',
                unsafe_allow_html=True)
    with st.container(key=f"followups_{index}", horizontal=True):
        for i, question in enumerate(picks):
            st.button(
                question,
                key=f"follow_{index}_{i}",
                on_click=queue_question,
                args=(question,),
            )


def on_feedback(index):
    choice = st.session_state.get(f"feedback_{index}")
    message = st.session_state.messages[index]
    if choice is None:
        message.pop("feedback", None)
        return
    message["feedback"] = "up" if choice == 1 else "down"
    if choice == 1:
        st.toast("Glad that helped!", icon="🎉")
    else:
        st.toast("Thanks, we'll use this to improve.", icon="🙏")


def render_assistant_message(message, index=None, latest=False):
    st.markdown(message["content"])
    render_meta(message)
    if message.get("error"):
        return
    render_sources(message.get("sources", []), message.get("retrieval"))
    if index is not None:
        st.feedback(
            "thumbs",
            key=f"feedback_{index}",
            on_change=on_feedback,
            args=(index,),
        )
        if latest:
            render_follow_ups(index)


def type_out(text):
    """Yield the answer a few words at a time, so it appears
    as if typed. Capped at about 1.5 s for long answers."""
    words = text.split(" ")
    delay = min(0.03, 1.5 / max(len(words), 1))
    for i, word in enumerate(words):
        yield word + (" " if i < len(words) - 1 else "")
        time.sleep(delay)


def render_steps(placeholder, elapsed):
    rows = []
    reached = [s for s in THINKING_STEPS if elapsed >= s[0]]
    for i, (_, icon, label) in enumerate(reached):
        if i < len(reached) - 1:
            rows.append(f'<div class="se-step done">✅ {label}</div>')
        else:
            rows.append(
                f'<div class="se-step now">{icon} {label}'
                '<span class="se-typing"><span></span><span></span>'
                "<span></span></span></div>"
            )
    placeholder.markdown("".join(rows), unsafe_allow_html=True)


def friendly_error(exc):
    text = str(exc).lower()
    if "api key" in text or "api_key" in text or "401" in text:
        return (
            "I can't reach the answer service right now because "
            "its API key is missing or invalid. Please check the "
            "`GROQ_API_KEY` in your `.env` file."
        )
    if "rate limit" in text or "429" in text:
        return (
            "The answer service is busy right now. Please wait a "
            "few seconds and try again."
        )
    if "connect" in text or "timeout" in text or "timed out" in text:
        return (
            "I couldn't connect to the answer service. Please check "
            "your internet connection and try again."
        )
    return (
        "Sorry, something went wrong while answering. Please try "
        "again in a moment."
    )


# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("### 🛍️ ShopEase Support")
    st.markdown(
        '<p class="se-side-note">Answers come from the ShopEase '
        "customer support knowledge base.</p>",
        unsafe_allow_html=True,
    )

    st.button(
        "＋ New chat",
        on_click=clear_chat,
        type="primary",
        use_container_width=True,
    )

    stats = session_stats()
    st.markdown("#### This chat")
    c1, c2 = st.columns(2)
    c1.metric("Questions", stats["questions"])
    c2.metric(
        "Avg reply",
        f"{stats['avg_seconds']:.1f} s" if stats["avg_seconds"] else "–",
    )
    c3, c4 = st.columns(2)
    c3.metric("Sources", stats["sources"])
    c4.metric(
        "Helpful",
        f"{stats['helpful']:.0%}" if stats["helpful"] is not None else "–",
    )

    if st.session_state.messages:
        st.download_button(
            "⬇️ Download chat",
            data=transcript_markdown(),
            file_name=f"shopease-chat-{datetime.now():%Y%m%d-%H%M}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.markdown("#### Settings")
    st.toggle("Show sources", key="show_sources")
    st.toggle("Typing effect", key="typing_effect")

    with st.expander("⚙️ Advanced retrieval"):
        for option, label in RETRIEVAL_OPTIONS.items():
            st.toggle(label, key=f"opt_{option}")
        st.caption(
            "Turn techniques off to compare answers. The reranker "
            "downloads a small model the first time it runs."
        )

    st.markdown("#### Try asking")
    for group, questions in EXAMPLE_QUESTIONS.items():
        with st.expander(group):
            for i, question in enumerate(questions):
                st.button(
                    question,
                    key=f"example_{group}_{i}",
                    on_click=queue_question,
                    args=(question,),
                    use_container_width=True,
                )

    st.divider()
    st.markdown("#### Need a human?")
    st.markdown(
        "📧 support@shopease.example  \n"
        "📞 +91-80000-12345  \n"
        "🕘 Mon–Sat, 9 AM–6 PM IST"
    )
    st.markdown(
        '<p class="se-side-note">This assistant cannot see your live '
        "orders, payments or account. Never share your OTP, CVV or "
        "password in chat.</p>",
        unsafe_allow_html=True,
    )


# ==========================================
# 7. HERO HEADER
# ==========================================

hour = datetime.now().hour
greeting = (
    "Good morning" if hour < 12
    else "Good afternoon" if hour < 17
    else "Good evening"
)

bubbles = "".join(
    f'<span class="se-bubble" style="left:{left}%;'
    f'animation-duration:{dur}s;animation-delay:{delay}s">{emoji}</span>'
    for emoji, left, dur, delay in [
        ("📦", 8, 9, 0), ("💳", 22, 11, 3), ("🛒", 38, 10, 6),
        ("🎁", 55, 12, 1), ("🚚", 70, 9, 4), ("⭐", 86, 11, 7),
    ]
)

stats = session_stats()
hero_stats = [
    "<span class='se-stat'>⚡ Answers in <b>seconds</b></span>",
    "<span class='se-stat'>📚 Backed by the <b>help centre</b></span>",
]
if stats["questions"]:
    hero_stats.append(
        f"<span class='se-stat'>💬 <b>{stats['questions']}</b> "
        f"question{'s' if stats['questions'] != 1 else ''} this chat</span>"
    )

st.markdown(
    f"""
    <div class="se-hero">
      {bubbles}
      <div class="se-hero-row">
        <div class="se-logo">🛍️</div>
        <div>
          <h1>ShopEase AI Support</h1>
          <div class="se-ticker-line">Instant help with
            <span class="se-ticker">
              <span>orders</span><span>returns</span>
              <span>refunds</span><span>payments</span>
              <span>orders</span>
            </span>
          </div>
        </div>
        <span class="se-status"><span class="se-dot"></span>Online 24/7</span>
      </div>
      <div class="se-stats">{''.join(hero_stats)}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 8. LOAD BACKEND WITH A VISIBLE STATE
# ==========================================

try:
    with st.spinner("Loading the ShopEase knowledge base..."):
        ask_question = load_backend()
except Exception as exc:
    logger.exception("Failed to load the RAG backend")
    st.error(
        "The support assistant couldn't start. Make sure you run the "
        "app from the project folder, `chroma_db/` exists, and the "
        "packages are installed."
    )
    with st.expander("Technical details"):
        st.code(f"{type(exc).__name__}: {exc}")
    st.stop()


# ==========================================
# 9. WELCOME SCREEN
# ==========================================

# One slot, so the whole welcome screen clears at once when a
# question comes in (no faded cards left while it's answered)
welcome_slot = st.empty()

if not st.session_state.messages and not st.session_state.pending_question:
    with welcome_slot.container():
        st.markdown(
            f"""
            <div class="se-intro">
              <h3>{greeting}! 👋 How can we help today?</h3>
              <p>Pick a topic to get started, or type your own question below.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for row in range(0, len(TOPICS), 3):
            cols = st.columns(3)
            for offset, col in enumerate(cols):
                i = row + offset
                if i >= len(TOPICS):
                    break
                topic = TOPICS[i]
                with col.container(key=f"topic_{i}"):
                    st.markdown(
                        f"""
                        <div class="se-topic-icon">{topic['icon']}</div>
                        <div class="se-topic-title">{topic['title']}</div>
                        <div class="se-topic-text">{topic['text']}</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.button(
                        "Ask →",
                        key=f"ask_btn_{i}",
                        on_click=queue_question,
                        args=(topic["question"],),
                        help=topic["question"],
                    )


# ==========================================
# 10. CHAT HISTORY
# ==========================================

last_index = len(st.session_state.messages) - 1

for index, message in enumerate(st.session_state.messages):
    avatar = USER_AVATAR if message["role"] == "user" else ASSISTANT_AVATAR
    with st.chat_message(message["role"], avatar=avatar):
        if message["role"] == "assistant":
            render_assistant_message(
                message, index, latest=(index == last_index)
            )
        else:
            st.markdown(message["content"])


# ==========================================
# 11. HANDLE A NEW QUESTION
# ==========================================

PLACEHOLDERS = [
    "Ask about orders, returns, refunds...",
    "e.g. Where is my refund?",
    "e.g. Can I pay with Cash on Delivery?",
    "e.g. How do I return a damaged item?",
]
if "placeholder" not in st.session_state:
    st.session_state.placeholder = random.choice(PLACEHOLDERS)

typed_question = st.chat_input(st.session_state.placeholder)

user_question = typed_question or st.session_state.pending_question
st.session_state.pending_question = None

if user_question:

    welcome_slot.empty()

    # Earlier turns, captured before adding the new question.
    # Failed answers are left out so they don't confuse the model.
    chat_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages
        if not m.get("error")
    ]

    st.session_state.messages.append({
        "role": "user",
        "content": user_question,
        "time": datetime.now().strftime("%H:%M"),
    })

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(user_question)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):

        started = time.perf_counter()
        steps = st.empty()

        try:
            future = get_executor().submit(
                ask_question,
                user_question,
                chat_history=chat_history,
                options=retrieval_options(),
            )
            # Animate the steps while the answer is prepared
            while not future.done():
                render_steps(steps, time.perf_counter() - started)
                time.sleep(0.12)
            result = future.result()
            steps.empty()

            message = {
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
                "retrieval": result.get("retrieval"),
                "response_type": result.get("response_type", "answer"),
                "seconds": round(time.perf_counter() - started, 1),
                "time": datetime.now().strftime("%H:%M"),
            }

        except Exception as exc:
            steps.empty()
            logger.exception("Failed to answer question")
            message = {
                "role": "assistant",
                "content": "⚠️ " + friendly_error(exc),
                "sources": [],
                "error": True,
                "time": datetime.now().strftime("%H:%M"),
            }

        if st.session_state.typing_effect and not message.get("error"):
            st.write_stream(type_out(message["content"]))
        st.session_state.messages.append(message)

    # Redraw so the sidebar stats, chips and follow-ups update
    st.rerun()
