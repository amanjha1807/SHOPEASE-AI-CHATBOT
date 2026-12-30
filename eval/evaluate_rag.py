"""Evaluate the ShopEase RAG system with Ragas.

Run from the project root (the folder with app.py):

    python eval/evaluate_rag.py --retrieval-only   # no LLM calls, about a minute
    python eval/evaluate_rag.py --limit 3          # quick check with the live models
    python eval/evaluate_rag.py                    # full run
    python eval/evaluate_rag.py --metrics all      # adds two more judge metrics

A run can be interrupted, or stop at Groq's daily limit, and picks up
where it left off when you start it again. See eval/README.md.
"""

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent

# rag_chain.py uses ./chroma_db and imports from src/
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Judge calls each metric makes per question (context_precision
# judges each of the 5 retrieved chunks separately)
JUDGE_CALLS = {
    "faithfulness": 2,
    "answer_relevancy": 1,
    "context_recall": 1,
    "answer_correctness": 3,
    "context_precision": 5,
}
CORE_METRICS = ["faithfulness", "answer_relevancy", "context_recall"]

ID_METRICS = ["id_context_recall", "id_context_precision", "mrr"]

# A longer wait than this means the daily limit, not the per-minute one
MAX_WAIT_SECONDS = 180


class DailyLimitReached(BaseException):
    """BaseException, so rag_chain's "multi-query failed, carry on
    without it" handler can't swallow it and quietly change what is
    being measured."""


# ==========================================
# TEST SET
# ==========================================

def section_id(heading):
    """"7.2 Cancellation after shipment" -> "7.2", "Q4. Can I..." -> "Q4"."""
    match = re.match(r"(Q\d+|\d+(?:\.\d+)?)\b", heading or "")
    return match.group(1) if match else (heading or "unknown")


def load_testset(path):
    questions = json.loads(Path(path).read_text(encoding="utf-8"))["questions"]
    for q in questions:
        q.setdefault("answerable", True)
        q.setdefault("chat_history", [])
        q.setdefault("standalone_question", q["question"])
    return questions


def check_testset(questions, index):
    """Stop if a section named in the test set is not in the index."""
    known = {section_id(heading(doc.metadata)) for doc in index.docs}
    missing = [
        f"{q['id']}: {s}" for q in questions if q["answerable"]
        for s in relevant_ids(q) if s not in known
    ]
    if missing:
        sys.exit("Sections in the test set that are not in chroma_db: " + ", ".join(missing))


def heading(metadata):
    return metadata.get("Header 3") or metadata.get("Header 2") or metadata.get("Header 1")


def relevant_ids(q):
    return {s for group in q["evidence"] for s in group} | set(q["also_relevant"])


# ==========================================
# RETRIEVAL METRICS (no LLM)
# ==========================================

async def score_retrieval(q, retrieved):
    """retrieved: section ids, best match first."""
    from ragas import SingleTurnSample
    warnings.filterwarnings("ignore", message="Importing IDBased", category=DeprecationWarning)
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    if not retrieved:
        return {name: 0.0 for name in ID_METRICS}

    # Several sections often state the same fact, and any one will do.
    # So recall counts facts covered, not sections found.
    facts = [str(n) for n in range(len(q["evidence"]))]
    covered = [f for f in facts if set(q["evidence"][int(f)]) & set(retrieved)]

    recall = await IDBasedContextRecall().single_turn_ascore(SingleTurnSample(
        retrieved_context_ids=covered or ["none"], reference_context_ids=facts))
    precision = await IDBasedContextPrecision().single_turn_ascore(SingleTurnSample(
        retrieved_context_ids=retrieved, reference_context_ids=sorted(relevant_ids(q))))

    required = {s for group in q["evidence"] for s in group}
    rank = next((n for n, s in enumerate(retrieved, 1) if s in required), None)

    return {
        "id_context_recall": float(recall),
        "id_context_precision": float(precision),
        "mrr": 1 / rank if rank else 0.0,
    }


SETUPS = [
    ("Vector search only", dict(hybrid=False, context_headers=False, rerank=False)),
    ("+ keyword search (hybrid)", dict(hybrid=True, context_headers=False, rerank=False)),
    ("+ section labels", dict(hybrid=True, context_headers=True, rerank=False)),
    ("+ reranker", dict(hybrid=True, context_headers=True, rerank=True)),
]


def retrieval_only(rag, questions, out_dir):
    """Compare retrieval setups. Uses the standalone wording of
    follow-ups and no multi-query, so it needs no LLM."""

    questions = [q for q in questions if q["answerable"]]
    table, detail = [], []

    for label, options in SETUPS:

        if options["rerank"] and rag.get_reranker() is None:
            print("Reranker model could not be loaded; skipping that setup.")
            continue

        rows = []
        for q in questions:
            text = q["standalone_question"]
            found, _ = rag.retrieve(text, text, (), {**options, "multi_query": False})
            ids = [section_id(heading(doc.metadata)) for doc, _ in found]
            scores = asyncio.run(score_retrieval(q, ids))
            rows.append(scores)
            detail.append({"setup": label, "id": q["id"], "question": text,
                           "retrieved": " ".join(ids),
                           "needed": " + ".join("/".join(g) for g in q["evidence"]),
                           **scores})
        table.append((label, {m: mean(r[m] for r in rows) for m in ID_METRICS}))

    lines = [
        "# ShopEase retrieval comparison", "",
        f"{datetime.now():%Y-%m-%d %H:%M}, {len(questions)} questions, top {rag.TOP_K} chunks, "
        "no LLM calls (multi-query off).", "",
        "| Setup | Context recall | Context precision | MRR |", "|---|---|---|---|",
    ]
    lines += [f"| {label} | " + " | ".join(fmt(s[m]) for m in ID_METRICS) + " |" for label, s in table]
    lines += ["", "## Questions with missing evidence", ""]
    misses = [d for d in detail if d["id_context_recall"] < 1]
    if misses:
        lines += ["| Setup | Question | Needed | Retrieved |", "|---|---|---|---|"]
        lines += [f"| {d['setup']} | {d['question']} | {d['needed']} | {d['retrieved'] or 'nothing'} |" for d in misses]
    else:
        lines.append("None: every setup found the needed sections for every question.")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "retrieval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(out_dir / "retrieval.csv", detail)
    print("\n".join(lines))
    print(f"\nSaved to {out_dir}")


# ==========================================
# STEP 1: ASK THE CHATBOT
# ==========================================

def wait_seconds(error):
    """Seconds Groq asks us to wait, or None if this is not a rate limit."""
    while error is not None:
        if getattr(error, "status_code", None) == 429:
            headers = getattr(getattr(error, "response", None), "headers", {})
            try:
                return float(headers.get("retry-after", 30))
            except ValueError:
                return 30.0
        error = error.__cause__ or error.__context__
    return None


class PacedLLM:
    """Wraps the chatbot's LLM: spaces calls out and waits for
    per-minute limits. Answers are not changed."""

    def __init__(self, llm, rpm):
        self.llm, self.gap, self.last = llm, 60 / rpm, 0.0

    def invoke(self, *args, **kwargs):
        while True:
            time.sleep(max(0, self.last + self.gap - time.monotonic()))
            self.last = time.monotonic()
            try:
                return self.llm.invoke(*args, **kwargs)
            except Exception as error:
                wait = wait_seconds(error)
                if wait is None:
                    raise
                if wait > MAX_WAIT_SECONDS:
                    raise DailyLimitReached("chatbot model") from error
                time.sleep(wait + 1)


def ask(rag, q, options):
    result = rag.ask_question(q["question"], q["chat_history"], options)
    return {
        "answer": result["answer"],
        "response_type": result["response_type"],
        "search_query": result["search_query"],
        "contexts": [s["content"] for s in result["sources"]],
        "retrieved": [section_id(s["section"]) for s in result["sources"]],
        "techniques": (result["retrieval"] or {}).get("techniques", []),
    }


DECLINE = re.compile(
    r"support@shopease\.example|(don.t|do not) have (any |enough )?(verified )?information"
    r"|can only help|not able to help|unable to", re.I)


def declined(record):
    """Out-of-scope questions should be turned down, not answered."""
    text = record["answer"].replace("\u2019", "'")
    return record["response_type"] == "fallback" or bool(DECLINE.search(text))


# ==========================================
# STEP 2: SCORE THE ANSWERS WITH RAGAS
# ==========================================

def build_judge(args, embedding_model):
    import httpx
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient
    from ragas.cache import DiskCacheBackend
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness, AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness)

    api_key = os.getenv("JUDGE_API_KEY") or os.getenv("GROQ_API_KEY")
    if not api_key:
        sys.exit("Set GROQ_API_KEY in .env (or JUDGE_API_KEY for another provider).")

    state = {"last": 0.0}

    async def pace(request: httpx.Request):
        delay = state["last"] + 60 / args.rpm - time.monotonic()
        state["last"] = max(time.monotonic(), state["last"] + 60 / args.rpm)
        if delay > 0:
            await asyncio.sleep(delay)

    client = AsyncOpenAI(
        api_key=api_key, base_url=args.judge_base_url, max_retries=0, timeout=120,
        http_client=DefaultAsyncHttpxClient(event_hooks={"request": [pace]}),
    )

    # Verdicts are cached per judge model, so a restarted run does not
    # pay for them twice
    cache_dir = EVAL_DIR / ".cache" / re.sub(r"\W+", "_", args.judge_model)

    extra = {"reasoning_effort": "low"} if "gpt-oss" in args.judge_model else {}
    llm = llm_factory(args.judge_model, client=client, temperature=0, max_tokens=4096,
                      cache=DiskCacheBackend(str(cache_dir)), **extra)

    class ChatbotEmbeddings(BaseRagasEmbedding):
        """The chatbot's own MiniLM model, so nothing extra is downloaded."""

        def embed_text(self, text, **kwargs):
            return embedding_model.embed_query(text)

        async def aembed_text(self, text, **kwargs):
            return self.embed_text(text)

    embeddings = ChatbotEmbeddings()

    return {
        "faithfulness": Faithfulness(llm=llm),
        # Ragas asks the judge 3 times by default. At temperature 0 the
        # repeats add little, and the disk cache would return the same one.
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=1),
        "context_recall": ContextRecall(llm=llm),
        "answer_correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
    }


async def judge_one(metric, name, q, record, support_line):
    question, reference = q["standalone_question"], q["reference"]
    answer, contexts = record["answer"], record["contexts"]

    if name in ("faithfulness", "context_recall", "context_precision") and not contexts:
        # The chatbot found nothing. No claims to check, and nothing recalled.
        return None if name == "faithfulness" else 0.0

    inputs = {
        # The support contact comes from the chatbot's prompt, not from a
        # chunk. Without it, "email support@..." would count as made up.
        "faithfulness": dict(user_input=question, response=answer,
                             retrieved_contexts=contexts + [support_line]),
        "answer_relevancy": dict(user_input=question, response=answer),
        "context_recall": dict(user_input=question, retrieved_contexts=contexts, reference=reference),
        "context_precision": dict(user_input=question, retrieved_contexts=contexts, reference=reference),
        "answer_correctness": dict(user_input=question, response=answer, reference=reference),
    }[name]

    failures = 0
    while True:
        try:
            value = float((await metric.ascore(**inputs)).value)
            return None if math.isnan(value) else round(value, 4)
        except Exception as error:
            wait = wait_seconds(error)
            if wait is not None:
                if wait > MAX_WAIT_SECONDS:
                    raise DailyLimitReached("judge model") from error
                await asyncio.sleep(wait + 1)
                continue
            if getattr(error, "status_code", None) in (401, 403):
                raise
            failures += 1      # e.g. the judge returned invalid JSON
            if failures == 3:
                raise


async def judge_all(metrics, questions, records, save, support_line):
    for n, q in enumerate(questions, 1):
        record = records[q["id"]]
        scores = record.setdefault("scores", {})
        errors = record.setdefault("errors", {})
        for name, metric in metrics.items():
            if name in scores:
                continue
            try:
                scores[name] = await judge_one(metric, name, q, record, support_line)
                errors.pop(name, None)
            except Exception as error:
                errors[name] = f"{type(error).__name__}: {error}"[:300]
            save()
        print(f"  [{n}/{len(questions)}] {q['id']}: " + ", ".join(
            f"{m} {fmt(scores.get(m))}" for m in metrics), flush=True)
        if len(errors) == len(metrics) and n == 1:
            sys.exit(f"The judge model is not working:\n{next(iter(errors.values()))}")


# ==========================================
# STEP 3: REPORT
# ==========================================

def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def fmt(value):
    return "-" if value is None else f"{value:.2f}"


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


MEANING = {
    "faithfulness": "Share of the answer's claims that the retrieved sections support",
    "answer_relevancy": "How directly the answer addresses the question",
    "context_recall": "Share of the reference answer found in the retrieved sections",
    "answer_correctness": "Agreement between the answer and the reference answer",
    "context_precision": "Whether useful sections are ranked above useless ones",
    "id_context_recall": "Share of needed facts whose section was retrieved (no LLM)",
    "id_context_precision": "Share of the retrieved sections that are relevant (no LLM)",
    "mrr": "1 / rank of the first needed section (no LLM, not a Ragas metric)",
}


def report(questions, records, metric_names, config, out_dir, stopped):
    names = metric_names + ID_METRICS
    answerable = [q for q in questions if q["answerable"] and q["id"] in records]
    out_of_scope = [q for q in questions if not q["answerable"] and q["id"] in records]

    def row(q):
        r = records[q["id"]]
        s = r.get("scores", {})
        return {"id": q["id"], "topic": q["topic"], "question": q["question"],
                **{m: s.get(m) for m in names}, "response_type": r["response_type"],
                "retrieved": " ".join(r["retrieved"]), "answer": r["answer"],
                "reference": q.get("reference", ""),
                "declined": "" if q["answerable"] else declined(r)}

    rows = [row(q) for q in answerable + out_of_scope]
    write_csv(out_dir / "scores.csv", rows)
    rows = rows[:len(answerable)]

    lines = ["# ShopEase Ragas evaluation", ""]
    if stopped:
        lines += [f"**Incomplete run:** {stopped}", ""]
    lines += [f"{datetime.now():%Y-%m-%d %H:%M}. Chatbot model `{config['chatbot_model']}`, judge "
              f"`{config['judge_model']}`, options {config['options']}.", "",
              "| Metric | Average | Lowest | Scored | What it measures |", "|---|---|---|---|---|"]
    for m in names:
        values = [r[m] for r in rows if r[m] is not None]
        lines.append(f"| {m} | {fmt(mean(values))} | {fmt(min(values, default=None))} | "
                     f"{len(values)}/{len(rows)} | {MEANING[m]} |")

    refused = [r["id"] for r in rows if r["response_type"] == "fallback"]
    ok = sum(declined(records[q["id"]]) for q in out_of_scope)
    lines += ["", f"Out-of-scope questions turned down: {ok} of {len(out_of_scope)}. "
              f"Answerable questions wrongly turned down: {len(refused)}"
              + (f" ({', '.join(refused)})." if refused else "."), ""]

    # Weakest first, by the average of the judge metrics
    ranked = sorted((r for r in rows if mean(r[m] for m in metric_names) is not None),
                    key=lambda r: mean(r[m] for m in metric_names))
    lines += ["## All questions, weakest first", "",
              "| Question | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    lines += [f"| {r['question']} | " + " | ".join(fmt(r[m]) for m in names) + " |" for r in ranked]

    lines += ["", "## Answers to read first", ""]
    for r in ranked[:5]:
        quoted = r["answer"].strip().replace("\n", "\n> ")
        lines += [f"### {r['question']}", "", f"> {quoted}", "", f"**Reference:** {r['reference']}", "",
                  f"**Retrieved:** {r['retrieved'] or 'nothing'}", ""]

    errors = [f"- {q['id']}, {m}: {e}" for q in answerable
              for m, e in records[q["id"]].get("errors", {}).items()]
    if errors:
        lines += ["## Scores that failed (run again to retry)", "", *errors, ""]

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[:lines.index("## All questions, weakest first")]))
    print(f"Saved to {out_dir}")


# ==========================================
# MAIN
# ==========================================

def fingerprint(testset, options, model):
    """Changes when the chatbot, its data or the questions change, so
    old answers are not mixed with new ones."""
    digest = hashlib.sha256(json.dumps([options, model], sort_keys=True).encode())
    for path in (PROJECT_ROOT / "src" / "rag_chain.py", PROJECT_ROOT / "src" / "llm.py", Path(testset)):
        digest.update(path.read_bytes())
    return digest


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate the ShopEase RAG system with Ragas.")
    p.add_argument("--retrieval-only", action="store_true", help="compare retrieval setups, no LLM calls")
    p.add_argument("--metrics", default="core",
                   help="core, all, or a comma-separated list of: " + ", ".join(JUDGE_CALLS))
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--ids", help="only these question ids, comma-separated")
    p.add_argument("--off", default="", help="techniques to switch off, e.g. rerank,multi_query")
    p.add_argument("--name", help="results folder name, to keep runs apart")
    p.add_argument("--fresh", action="store_true", help="ask the chatbot again instead of reusing saved answers")
    p.add_argument("--testset", default=str(EVAL_DIR / "testset.json"))
    p.add_argument("--judge-model", default="openai/gpt-oss-120b")
    p.add_argument("--judge-base-url", default=GROQ_BASE_URL)
    p.add_argument("--rpm", type=float, default=9, help="most requests per minute, per model")
    args = p.parse_args()

    args.metrics = {"core": CORE_METRICS, "all": list(JUDGE_CALLS)}.get(
        args.metrics, [m.strip() for m in args.metrics.split(",")])
    unknown = set(args.metrics) - set(JUDGE_CALLS)
    if unknown:
        p.error("unknown metric: " + ", ".join(sorted(unknown)))
    args.off = [t.strip() for t in args.off.split(",") if t.strip()]
    return args


def main():
    args = parse_args()

    questions = load_testset(args.testset)
    if args.ids:
        wanted = [i.strip() for i in args.ids.split(",")]
        unknown = set(wanted) - {q["id"] for q in questions}
        if unknown:
            sys.exit("No such question id: " + ", ".join(sorted(unknown)))
        questions = [q for q in questions if q["id"] in wanted]
    if args.limit:
        questions = questions[:args.limit]

    print("Loading the chatbot...")
    from src import rag_chain as rag

    unknown = set(args.off) - set(rag.DEFAULT_OPTIONS)
    if unknown:
        sys.exit("Unknown technique in --off: " + ", ".join(sorted(unknown)))
    check_testset(questions, rag.get_index())

    if args.retrieval_only:
        retrieval_only(rag, questions, EVAL_DIR / "results" / (args.name or "retrieval"))
        return

    options = {**rag.DEFAULT_OPTIONS, **{t: False for t in args.off}}
    if options["rerank"] and rag.get_reranker() is None:
        sys.exit("The reranker model could not be loaded, so this would not measure your real "
                 "setup. Check your internet connection, or add --off rerank.")

    chatbot_model = getattr(rag.llm, "model_name", "unknown")
    print_name = args.name or ("no-" + "-".join(sorted(args.off)) if args.off else "full")
    out_dir = EVAL_DIR / "results" / print_name
    out_dir.mkdir(parents=True, exist_ok=True)
    data_file = out_dir / "answers.json"

    digest = fingerprint(args.testset, options, chatbot_model)
    digest.update("\n".join(sorted(d.page_content for d in rag.get_index().docs)).encode())
    key = digest.hexdigest()

    records = {}
    if data_file.exists() and not args.fresh:
        saved = json.loads(data_file.read_text(encoding="utf-8"))
        if saved["key"] == key:
            records = saved["records"]
            if saved["judge_model"] != args.judge_model:
                for r in records.values():
                    r["scores"] = {k: v for k, v in r.get("scores", {}).items() if k in ID_METRICS}
                    r["errors"] = {}
        else:
            print("The chatbot, knowledge base or test set changed, so all questions are asked again.")

    def save():
        temp = data_file.with_suffix(".tmp")
        temp.write_text(json.dumps({"key": key, "judge_model": args.judge_model, "records": records},
                                   indent=1, ensure_ascii=False), encoding="utf-8")
        temp.replace(data_file)

    answerable = [q for q in questions if q["answerable"]]
    todo = [q for q in questions if q["id"] not in records]
    calls = sum(JUDGE_CALLS[m] for q in answerable for m in args.metrics
                if m not in records.get(q["id"], {}).get("scores", {}))
    print(f"{len(todo)} questions to ask, up to {calls} judge calls "
          f"(at least {(len(todo) * 2 + calls) / args.rpm:.0f} min at {args.rpm:g} requests a minute).")

    stopped = None
    try:
        rag.llm = PacedLLM(rag.llm, args.rpm)
        for n, q in enumerate(todo, 1):
            records[q["id"]] = ask(rag, q, options)
            if q["answerable"]:
                records[q["id"]]["scores"] = asyncio.run(
                    score_retrieval(q, records[q["id"]]["retrieved"]))
            save()
            print(f"  [{n}/{len(todo)}] asked: {q['question']}", flush=True)

        if answerable:
            print("Scoring with", args.judge_model)
            metrics = build_judge(args, rag.embedding_model)
            asyncio.run(judge_all({m: metrics[m] for m in args.metrics}, answerable, records, save,
                                  f"ShopEase human support: {rag.SUPPORT_CONTACT}"))
    except DailyLimitReached as limit:
        stopped = (f"Groq's daily limit for the {limit} was reached. Run the same command again "
                   "tomorrow and it continues from here.")
    except KeyboardInterrupt:
        stopped = "interrupted. Run the same command again to continue."

    if records:
        config = {"chatbot_model": chatbot_model, "judge_model": args.judge_model,
                  "options": ", ".join(k for k, v in options.items() if v) or "all off"}
        report([q for q in questions if q["id"] in records], records, args.metrics, config, out_dir, stopped)
    elif stopped:
        print(stopped)


if __name__ == "__main__":
    main()
