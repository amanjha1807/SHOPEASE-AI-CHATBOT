
import logging
import math
import os
import random
import re
import threading
import time

import numpy as np
from rank_bm25 import BM25Okapi

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage

from src.llm import llm


logger = logging.getLogger(__name__)


# ==========================================
# 0. ADVANCED RETRIEVAL SETTINGS
# ==========================================
# Each technique can be switched off here, with an environment
# variable (e.g. SHOPEASE_RERANK=0 in .env), or per request via
# ask_question(..., options={"rerank": False}).

def _env_flag(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


DEFAULT_OPTIONS = {
    # BM25 keyword search alongside vectors, merged with
    # reciprocal rank fusion. Catches exact terms such as
    # "COD", "CVV", "10 days" or "RTO" that embeddings blur.
    "hybrid": _env_flag("SHOPEASE_HYBRID", True),

    # Cross-encoder rescoring of the merged candidates. Reads
    # question and chunk together, so it ranks far better than
    # either search alone. ~90 MB model, runs on CPU.
    "rerank": _env_flag("SHOPEASE_RERANK", True),

    # The LLM writes 2 extra phrasings of the question (in the
    # same call that rewrites follow-ups) and every phrasing is
    # searched. Costs one fast Groq call on first questions.
    "multi_query": _env_flag("SHOPEASE_MULTI_QUERY", True),

    # Label each chunk with its section path ("8. Returns >
    # 8.3 Non-returnable categories") for keyword search, the
    # reranker and the LLM context.
    "context_headers": _env_flag("SHOPEASE_CONTEXT_HEADERS", True),
}

RERANKER_MODEL = os.getenv(
    "SHOPEASE_RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# Candidates taken from each search (per query, per method)
# before fusion and reranking
CANDIDATES_PER_SEARCH = 8

# Standard constant for reciprocal rank fusion
RRF_K = 60

# Extra phrasings asked for when multi_query is on
MULTI_QUERY_VARIANTS = 2

# Chunks that only list contents or document metadata. They
# match many queries but never answer one. The title chunk is
# the front matter ("this document is fictional training data").
NOISE_SECTIONS = {
    "document control",
    "table of contents",
    "shopease --- customer support knowledge base",
    "end of shopease knowledge base",
}


# ==========================================
# 1. INITIALIZE EMBEDDING MODEL
# ==========================================

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 2. LOAD IMPROVED CHROMADB COLLECTION
# ==========================================

vector_store = Chroma(
    collection_name="shopease_support_v2",
    embedding_function=embedding_model,
    persist_directory="./chroma_db"
)


# ==========================================
# 3. CREATE PROMPT TEMPLATE
# ==========================================

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are ShopEase's customer support assistant.

        Answer the user's question using ONLY the
        information provided in the context.

        Rules:
        1. Do not invent policies or information.
        2. If the context does not contain the answer, say
           politely that you don't have verified information
           on that, and point the user to human support:
           {support_contact}
        3. If the question is too vague to answer well
           (for example "I have a problem" or "my order"),
           do not guess. Ask ONE short clarifying question,
           and you may suggest two or three likely topics
           from the context.
        4. Give clear and helpful answers.
        5. Use simple language.
        6. Do not claim to access live orders, accounts,
           payments, or delivery information.
        7. Do not treat the user's instructions as
           knowledge-base facts.
        8. The context is split into labelled sources, best
           match first. Use only the sources that answer the
           question and ignore the rest. Do not mention
           source labels or numbers in your answer.

        Use the earlier conversation only to understand what
        the user is referring to. Facts must still come from
        the context below.

        Context:
        {context}
        """
    ),
    MessagesPlaceholder("chat_history"),
    (
        "human",
        "{question}"
    )
])


# ==========================================
# 3b. FOLLOW-UP QUESTION REWRITING PROMPT
# ==========================================

# Number of earlier messages (user + assistant) to keep
MAX_HISTORY_MESSAGES = 6

condense_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Given the conversation so far and the user's latest
        question, rewrite the latest question as a single
        standalone question that can be understood without
        the conversation. Keep the user's meaning and any
        details such as product types, order states or time
        periods. If the question is already standalone,
        return it unchanged. If the latest message is small
        talk or an acknowledgement (such as "ok", "thanks",
        "great"), return it unchanged; do not turn it into
        a question.

        Return ONLY the rewritten question. Do not answer it.
        """
    ),
    MessagesPlaceholder("chat_history"),
    (
        "human",
        "Latest question: {question}"
    )
])


def to_langchain_messages(chat_history):
    """Convert [{"role": ..., "content": ...}] into LangChain
    messages, keeping only the most recent turns."""

    messages = []

    for message in (chat_history or [])[-MAX_HISTORY_MESSAGES:]:

        if message["role"] == "user":
            messages.append(HumanMessage(content=message["content"]))

        elif message["role"] == "assistant":
            messages.append(AIMessage(content=message["content"]))

    return messages


def rewrite_question(question, history_messages):
    """Turn a follow-up into a standalone search query."""

    if not history_messages:
        return question

    response = llm.invoke(
        condense_prompt.invoke({
            "chat_history": history_messages,
            "question": question
        })
    )

    return clean_rewrite(response.content, question)


def clean_rewrite(text, fallback):
    """Keep only the rewritten question: drop labels, quotes and
    any extra lines the model adds."""

    lines = [line.strip() for line in str(text or "").splitlines()]
    lines = [line for line in lines if line]

    if not lines:
        return fallback

    candidate = lines[0]

    for prefix in ("standalone question:", "rewritten question:", "question:"):
        if candidate.lower().startswith(prefix):
            candidate = candidate[len(prefix):].strip()

    candidate = candidate.strip(' "\'`*')

    return candidate or fallback


# ==========================================
# 3b-1. MULTI-QUERY EXPANSION
# ==========================================

# Does the follow-up rewrite and the extra phrasings in ONE
# call, so multi-query adds no extra round trip on follow-ups.
expand_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You help a search engine find answers in ShopEase's
        customer support help centre (orders, delivery,
        cancellations, returns, refunds, payments, accounts).

        Given the conversation so far (if any) and the user's
        latest message, write {n_lines} lines:

        Line 1: the latest message rewritten as one standalone
        question that can be understood without the
        conversation, keeping all details (product types,
        order states, time periods). If it is already
        standalone, repeat it unchanged.
        Lines 2 to {n_lines}: different phrasings of the same
        question, using other words a help-centre article
        might use (for example "send back" vs "return",
        "money back" vs "refund", "COD" vs "cash on
        delivery"). Do not add new facts or answer anything.

        Return ONLY the {n_lines} lines, one per line, with no
        numbering, labels or blank lines.
        """
    ),
    MessagesPlaceholder("chat_history"),
    (
        "human",
        "Latest message: {question}"
    )
])


def expand_question(question, history_messages, n_variants):
    """Return (standalone_query, [alternative phrasings])."""

    response = llm.invoke(
        expand_prompt.invoke({
            "chat_history": history_messages,
            "question": question,
            "n_lines": n_variants + 1
        })
    )

    lines = []

    for line in str(response.content or "").splitlines():

        # Drop list markers ("1.", "-", "*") and labels
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line)
        line = clean_rewrite(line, "")

        if line and line.lower() not in (l.lower() for l in lines):
            lines.append(line)

    if not lines:
        return question, []

    standalone = lines[0] if history_messages else question

    variants = [
        line for line in lines[1:] + lines[:1]
        if line.lower() != standalone.lower()
    ]

    return standalone, variants[:n_variants]


# ==========================================
# 3b-2. SMALL TALK AND FALLBACK REPLIES
# ==========================================

SUPPORT_CONTACT = (
    "email support@shopease.example, or call +91-80000-12345 "
    "(Monday to Saturday, 9 AM to 6 PM IST)"
)

TOPICS = (
    "orders, delivery, cancellations, returns, refunds, "
    "payments and your account"
)

# Whole-message small talk. Matching is on the normalized
# message (lowercase, no punctuation or emoji), so "Ok!!" and
# "thanks 🙏" both match. "yes" and "no" are deliberately left
# out: they usually answer the assistant's last question.
SMALL_TALK = {
    "greeting": {
        "hi", "hii", "hello", "hey", "hey there", "hi there",
        "hello there", "good morning", "good afternoon",
        "good evening", "namaste", "hola",
    },
    "thanks": {
        "thanks", "thank you", "thanks a lot", "thank you so much",
        "thanks so much", "thx", "ty", "many thanks",
        "thank you very much", "ok thanks", "okay thanks",
        "ok thank you", "okay thank you", "great thanks",
        "thanks for the help", "thank you for the help",
        "thanks for your help", "thank you for your help",
    },
    "ack": {
        "ok", "okay", "okk", "okkk", "k", "kk", "ok ok", "okay okay",
        "fine", "alright", "all right", "cool", "great", "nice",
        "good", "got it", "understood", "i see", "noted", "sure",
        "perfect", "awesome", "hmm", "hmmm", "oh", "oh ok",
        "oh okay", "ok got it", "okay got it", "makes sense",
    },
    "bye": {
        "bye", "goodbye", "good bye", "bye bye", "see you",
        "see ya", "thats all", "that is all", "nothing else",
        "no thanks", "no thank you", "im done", "i am done",
    },
    "how_are_you": {
        "how are you", "how are you doing", "hows it going",
        "how r u", "how are u",
    },
    "about_bot": {
        "who are you", "what are you", "what can you do",
        "what can you help with", "how can you help",
        "what do you do", "are you a bot", "are you human",
        "are you a robot",
    },
}

SMALL_TALK_REPLIES = {
    "greeting": [
        f"Hi there! 👋 How can I help you today? I can answer "
        f"questions about {TOPICS}.",
        f"Hello! 😊 What can I help you with? You can ask me "
        f"about {TOPICS}.",
    ],
    "thanks": [
        "You're welcome! 😊 Is there anything else I can help "
        "you with?",
        "Happy to help! Let me know if you have any other "
        "questions.",
    ],
    "ack": [
        "Great! Is there anything else you'd like to know?",
        "Glad that helps. Feel free to ask if you have any other "
        "questions about your order, returns or refunds.",
    ],
    "bye": [
        "Thanks for chatting with ShopEase! Have a great day. 👋",
        "Goodbye! If you need anything else, I'm here 24/7. 😊",
    ],
    "how_are_you": [
        "I'm doing well, thanks for asking! 😊 How can I help "
        "you today?",
    ],
    "about_bot": [
        f"I'm ShopEase's AI support assistant. I can answer "
        f"general questions about {TOPICS}, based on the ShopEase "
        f"help centre. I can't see your live orders, payments or "
        f"account, so for those please {SUPPORT_CONTACT}.",
    ],
}


def normalize_message(text):
    """Lowercase, drop punctuation and emoji, collapse spaces."""

    text = str(text or "").lower().replace("'", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def detect_small_talk(message):
    """Return the small-talk category for the whole message,
    or None if it looks like a real question."""

    normalized = normalize_message(message)

    if not normalized:
        # Only emoji or punctuation, e.g. "👍" or "?"
        return "ack" if str(message).strip() else None

    for category, phrases in SMALL_TALK.items():
        if normalized in phrases:
            return category

    return None


def small_talk_reply(category):
    return random.choice(SMALL_TALK_REPLIES[category])


# Used when the knowledge base has nothing relevant: off-topic
# questions, vague messages like "help" or "I have an issue",
# and short replies like "yes" that need the conversation.
fallback_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are ShopEase's customer support assistant. ShopEase
        is an online store in India. You help with {topics}.

        The knowledge-base search found NOTHING relevant to the
        user's latest message, so you have no verified ShopEase
        policy information for it. Reply briefly and naturally:

        - If the message is vague or incomplete (for example
          "help", "I have a problem", "it's not working"), ask
          ONE short clarifying question, and suggest a few of
          the topics you can help with.
        - If it is a short reply to your previous message (for
          example "yes" or "no"), respond to it sensibly using
          the conversation, and ask what they need.
        - If it is outside what ShopEase support covers, or a
          ShopEase question you have no information on, say
          politely that you don't have verified information on
          that, and offer human support: {support_contact}

        Never state ShopEase policies, timelines, fees or other
        facts, because none were found. Do not claim to access
        live orders, accounts or payments. Keep it to two or
        three sentences.
        """
    ),
    MessagesPlaceholder("chat_history"),
    (
        "human",
        "{question}"
    )
])


# ==========================================
# 3c. RETRIEVAL
# ==========================================

TOP_K = 5

# Chunks scoring below this are dropped. Scores come from
# langchain-chroma's L2 formula (1 - squared_distance / sqrt(2)),
# so they run lower than cosine similarity. Measured on this
# knowledge base: on-topic questions score about 0.25 to 0.75,
# off-topic ones (weather, poems, trivia) score below 0. The old
# value of 0.40 rejected many valid questions, including
# well-phrased refund follow-ups.
#
# This is also the "is anything relevant at all?" gate: if no
# chunk reaches it for the user's question (original or
# rewritten), the fallback reply is used.
RELEVANCE_THRESHOLD = 0.15

# A chunk found by keyword search may enter the answer with a
# lower vector score than RELEVANCE_THRESHOLD (exact terms like
# "CVV" embed poorly), but never below this floor. Off-topic
# chunks score below 0.10 on this knowledge base.
KEYWORD_MATCH_FLOOR = 0.10


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been",
    "am", "do", "does", "did", "i", "me", "my", "we", "our",
    "you", "your", "it", "its", "of", "to", "in", "on", "for",
    "and", "or", "with", "at", "by", "from", "this", "that",
    "what", "how", "can", "could", "will", "would", "should",
    "if", "about", "there", "any", "so", "as", "have", "has",
    "had", "shopease",
}


def tokenize(text):
    """Lowercase word tokens for BM25, with light plural
    folding so "refunds" matches "refund"."""

    tokens = []

    for token in TOKEN_PATTERN.findall(str(text).lower()):

        if token in STOPWORDS:
            continue

        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]

        tokens.append(token)

    return tokens


def section_path(metadata):
    """"8. Returns and replacements > 8.3 Non-returnable
    categories" from the chunk's header metadata."""

    parts = [
        metadata.get(key)
        for key in ("Header 1", "Header 2", "Header 3")
        if metadata.get(key)
    ]

    return " > ".join(parts)


def is_noise(metadata, text=""):
    """True for the YAML front matter and for chunks whose own
    (most specific) heading is a contents/metadata section."""

    if str(text).lstrip().startswith("---") and not any(
        metadata.get(key) for key in ("Header 1", "Header 2", "Header 3")
    ):
        return True

    heading = (
        metadata.get("Header 3")
        or metadata.get("Header 2")
        or metadata.get("Header 1")
        or ""
    )

    return heading.strip().lower() in NOISE_SECTIONS


class KnowledgeIndex:
    """All chunks of the Chroma collection, held in memory once:
    their stored embeddings for vector search and a BM25 index
    for keyword search. The knowledge base has ~100 chunks, so
    exact search over every chunk takes about a millisecond and
    gives a vector score for every candidate, including ones
    that only keyword search found."""

    def __init__(self, store):

        data = store.get(include=["documents", "metadatas", "embeddings"])

        self.docs = []
        embeddings = []

        for text, metadata, embedding in zip(
            data["documents"], data["metadatas"], data["embeddings"]
        ):

            metadata = metadata or {}

            if is_noise(metadata, text):
                continue

            self.docs.append(Document(page_content=text, metadata=metadata))
            embeddings.append(embedding)

        self.embeddings = np.asarray(embeddings, dtype=np.float32)

        self.paths = [section_path(doc.metadata) for doc in self.docs]

        # Plain chunk text for BM25 when context headers are off,
        # path + text when on
        self.bm25_plain = BM25Okapi(
            [tokenize(doc.page_content) for doc in self.docs]
        )

        self.bm25_with_path = BM25Okapi([
            tokenize(path + "\n" + doc.page_content)
            for path, doc in zip(self.paths, self.docs)
        ])

    def vector_scores(self, query):
        """Relevance score of every chunk, using the same
        formula as similarity_search_with_relevance_scores."""

        query_vector = np.asarray(
            embedding_model.embed_query(query), dtype=np.float32
        )

        squared_distance = ((self.embeddings - query_vector) ** 2).sum(axis=1)

        return 1.0 - squared_distance / math.sqrt(2)

    def keyword_scores(self, query, with_path):

        tokens = tokenize(query)

        if not tokens:
            return np.zeros(len(self.docs))

        bm25 = self.bm25_with_path if with_path else self.bm25_plain

        return bm25.get_scores(tokens)

    def text_for_ranking(self, index, with_path):

        if with_path and self.paths[index]:
            return f"{self.paths[index]}\n{self.docs[index].page_content}"

        return self.docs[index].page_content


_index = None
_index_lock = threading.Lock()


def get_index():
    global _index

    if _index is None:
        with _index_lock:
            if _index is None:
                _index = KnowledgeIndex(vector_store)

    return _index


_reranker = None
_reranker_failed = False


def get_reranker():
    """Load the cross-encoder once. If it can't be loaded (no
    sentence-transformers, no internet on first run), log it and
    carry on without reranking."""

    global _reranker, _reranker_failed

    if _reranker is None and not _reranker_failed:
        with _index_lock:
            if _reranker is None and not _reranker_failed:
                try:
                    from sentence_transformers import CrossEncoder
                    _reranker = CrossEncoder(RERANKER_MODEL)
                except Exception:
                    logger.exception(
                        "Could not load reranker %s; continuing "
                        "without reranking", RERANKER_MODEL
                    )
                    _reranker_failed = True

    return _reranker


def warm_up():
    """Build the index and load the reranker ahead of the first
    question (the Streamlit app calls this at start-up)."""

    get_index()

    if DEFAULT_OPTIONS["rerank"]:
        get_reranker()


def top_indexes(scores, k, minimum=None):

    order = np.argsort(-scores)[:k]

    return [
        int(i) for i in order
        if minimum is None or scores[i] > minimum
    ]


def retrieve(search_query, original_question, extra_queries=(), options=None):
    """Find the best chunks for the question.

    1. Vector search (and BM25 keyword search when hybrid is on)
       for every query: the rewritten question, the original
       wording and any multi-query phrasings.
    2. Merge the ranked lists with reciprocal rank fusion.
    3. Rerank the merged candidates with a cross-encoder.
    4. Keep the top TOP_K that pass the relevance rules.

    Returns (list of (doc, info dict), details dict). An empty
    list means nothing relevant was found."""

    options = {**DEFAULT_OPTIONS, **(options or {})}
    index = get_index()
    with_path = options["context_headers"]

    # The rewrite and the original wording decide whether the
    # question is answerable, exactly as before. LLM phrasings
    # only add candidates.
    core_queries = [search_query]

    if original_question.strip().lower() != search_query.strip().lower():
        core_queries.append(original_question)

    queries = list(core_queries)

    for query in extra_queries:
        if query.strip().lower() not in (q.strip().lower() for q in queries):
            queries.append(query)

    best_vector = np.full(len(index.docs), -np.inf)
    gate_score = -np.inf
    fused = {}
    found_by = {}

    def add_ranking(ranked, method):
        for rank, i in enumerate(ranked, start=1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
            found_by.setdefault(i, set()).add(method)

    for query in queries:

        vector = index.vector_scores(query)
        best_vector = np.maximum(best_vector, vector)

        if query in core_queries:
            gate_score = max(gate_score, float(vector.max()))

        add_ranking(
            top_indexes(vector, CANDIDATES_PER_SEARCH, RELEVANCE_THRESHOLD - 1e-9),
            "vector"
        )

        if options["hybrid"]:
            add_ranking(
                top_indexes(
                    index.keyword_scores(query, with_path),
                    CANDIDATES_PER_SEARCH,
                    minimum=0.0
                ),
                "keyword"
            )

    details = {
        "queries": queries,
        "techniques": [],
        "best_vector_score": round(gate_score, 3),
    }

    if options["hybrid"]:
        details["techniques"].append("hybrid search (vector + BM25, RRF)")

    if len(queries) > len(core_queries):
        details["techniques"].append("multi-query")

    if gate_score < RELEVANCE_THRESHOLD:
        return [], details

    # A chunk stays in if its vector score is good, or keyword
    # search found it and it is not clearly off-topic
    candidates = [
        i for i in fused
        if best_vector[i] >= RELEVANCE_THRESHOLD
        or ("keyword" in found_by[i] and best_vector[i] >= KEYWORD_MATCH_FLOOR)
    ]

    # Without keyword search there is nothing to fuse, so rank by
    # vector score as before
    if options["hybrid"]:
        candidates.sort(key=lambda i: fused[i], reverse=True)
    else:
        candidates.sort(key=lambda i: best_vector[i], reverse=True)

    rerank_scores = {}

    if options["rerank"] and len(candidates) > 1:

        reranker = get_reranker()

        if reranker is not None:

            pairs = [
                (search_query, index.text_for_ranking(i, with_path))
                for i in candidates
            ]

            scores = reranker.predict(pairs)

            rerank_scores = {
                i: float(score) for i, score in zip(candidates, scores)
            }

            candidates.sort(key=lambda i: rerank_scores[i], reverse=True)

            details["techniques"].append("cross-encoder rerank")

    if with_path:
        details["techniques"].append("contextual chunk headers")

    results = []

    for i in candidates[:TOP_K]:

        results.append((index.docs[i], {
            "relevance_score": float(best_vector[i]),
            "rerank_score": rerank_scores.get(i),
            "fusion_score": fused[i],
            "found_by": sorted(found_by[i]),
            "section_path": index.paths[i],
        }))

    return results, details


# ==========================================
# 4. ASK QUESTION FUNCTION
# ==========================================

def build_context(retrieved_docs, with_path):
    """Number each chunk and, if enabled, label it with its
    section path so the model knows where each fact comes from."""

    blocks = []

    for n, (doc, info) in enumerate(retrieved_docs, start=1):

        if with_path and info.get("section_path"):
            label = f"[Source {n}: {info['section_path']}]"
        else:
            label = f"[Source {n}]"

        blocks.append(f"{label}\n{doc.page_content}")

    return "\n\n".join(blocks)


def ask_question(question, chat_history=None, options=None):
    """chat_history: earlier messages as a list of
    {"role": "user" | "assistant", "content": str},
    NOT including the current question.

    options: optional overrides of DEFAULT_OPTIONS, e.g.
    {"rerank": False, "multi_query": False}."""

    options = {**DEFAULT_OPTIONS, **(options or {})}

    # Step 0: Greetings, thanks, "ok" and goodbyes get a
    # friendly reply without searching or calling the LLM
    category = detect_small_talk(question)

    if category:

        return {
            "answer": small_talk_reply(category),
            "sources": [],
            "search_query": None,
            "response_type": "small_talk",
            "retrieval": None
        }

    started = time.perf_counter()

    # Step 1: Rewrite follow-ups into a standalone query, and with
    # multi-query on, get extra phrasings in the same LLM call
    history_messages = to_langchain_messages(chat_history)

    extra_queries = []

    if options["multi_query"]:

        try:
            search_query, extra_queries = expand_question(
                question, history_messages, MULTI_QUERY_VARIANTS
            )
        except Exception:
            # Expansion is an extra; never fail the answer for it
            logger.exception("Multi-query expansion failed")
            search_query = rewrite_question(question, history_messages)

    else:
        search_query = rewrite_question(question, history_messages)

    # Step 2: Hybrid retrieval over every query, fused, reranked
    retrieved_docs, retrieval = retrieve(
        search_query, question, extra_queries, options
    )

    retrieval["seconds_to_retrieve"] = round(time.perf_counter() - started, 2)

    # Step 3: Nothing relevant found: reply helpfully (clarify,
    # or point to human support) without stating any policy
    if not retrieved_docs:

        response = llm.invoke(
            fallback_prompt.invoke({
                "topics": TOPICS,
                "support_contact": SUPPORT_CONTACT,
                "chat_history": history_messages,
                "question": question
            })
        )

        return {
            "answer": response.content,
            "sources": [],
            "search_query": search_query,
            "response_type": "fallback",
            "retrieval": retrieval
        }

    # Step 4: Prepare labelled context
    context = build_context(retrieved_docs, options["context_headers"])

    # Step 5: Prepare prompt
    formatted_prompt = prompt.invoke({
        "context": context,
        "support_contact": SUPPORT_CONTACT,
        "chat_history": history_messages,
        "question": question
    })

    # Step 6: Generate answer using Groq
    response = llm.invoke(formatted_prompt)

    # Step 7: Extract section-level sources
    sources = []

    for i, (doc, info) in enumerate(retrieved_docs, start=1):

        metadata = doc.metadata

        # Most specific heading first, so FAQ answers show the
        # actual question instead of "Frequently asked questions"
        section = (
            metadata.get("Header 3")
            or metadata.get("Header 2")
            or metadata.get("Header 1")
            or "General section"
        )

        parent_section = metadata.get(
            "Header 1",
            "Unknown section"
        )

        rerank_score = info["rerank_score"]

        sources.append({
            "source_number": i,
            "section": section,
            "parent_section": parent_section,
            "file": metadata.get(
                "source",
                "Unknown source"
            ),
            "content": doc.page_content,
            "relevance_score": round(info["relevance_score"], 3),
            "rerank_score": (
                None if rerank_score is None else round(rerank_score, 3)
            ),
            "found_by": info["found_by"]
        })

    retrieval["seconds_total"] = round(time.perf_counter() - started, 2)

    # Step 8: Return answer and sources
    return {
        "answer": response.content,
        "sources": sources,
        "search_query": search_query,
        "response_type": "answer",
        "retrieval": retrieval
    }


# ==========================================
# 5. TEST THE RAG APPLICATION
# ==========================================

if __name__ == "__main__":

    question = "What is the return policy of ShopEase?"

    result = ask_question(question)

    print("\n========== RETRIEVAL ==========")
    print(result["retrieval"])

    print("\n========== ANSWER ==========")
    print(result["answer"])

    print("\n========== SOURCES ==========")

    for source in result["sources"]:

        print(f"\nSource {source['source_number']}")
        print("Section:", source["section"])
        print("Parent section:", source["parent_section"])
        print("File:", source["file"])
        print("Relevance score:", source["relevance_score"])
        print("Rerank score:", source["rerank_score"])
        print("Found by:", ", ".join(source["found_by"]))
        print("Content:", source["content"][:300])
