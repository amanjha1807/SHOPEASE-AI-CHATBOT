"""Show, step by step, how one question is retrieved:
vector search, BM25 keyword search, reciprocal rank fusion,
cross-encoder reranking and the final chunks sent to the LLM.

Run from the project root:
    python explain_retrieval.py "Can I pay cash on delivery for a phone?"
Add --no-rerank to skip the reranker. No LLM call is made, so the
question is searched as typed (no rewrite or multi-query).
"""

import sys

import numpy as np

from src import rag_chain as r


def short(text, width=90):
    text = str(text)
    return text if len(text) <= width else text[: width - 1] + "…"


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    use_rerank = "--no-rerank" not in sys.argv
    query = " ".join(args) or (
        "Can I pay cash on delivery for a phone and is there an extra fee?"
    )

    index = r.get_index()
    with_path = r.DEFAULT_OPTIONS["context_headers"]
    n = r.CANDIDATES_PER_SEARCH
    label = lambda i: index.paths[i] or "(no heading)"

    print(f"# Retrieval walkthrough\n\n**Query:** {query}\n")
    print(f"Chunks searched: {len(index.docs)} · candidates per search: {n} "
          f"· RRF k = {r.RRF_K} · final chunks: {r.TOP_K}\n")

    vec = index.vector_scores(query)
    kw = index.keyword_scores(query, with_path)
    print("BM25 tokens: `" + " ".join(r.tokenize(query)) + "`\n")

    vec_rank = r.top_indexes(vec, n, r.RELEVANCE_THRESHOLD - 1e-9)
    kw_rank = r.top_indexes(kw, n, minimum=0.0)

    print("## Step 1: vector search (meaning)\n")
    print("| Rank | Section | Vector score |\n|---|---|---|")
    for rank, i in enumerate(vec_rank, 1):
        print(f"| {rank} | {short(label(i))} | {vec[i]:.3f} |")

    print("\n## Step 2: BM25 keyword search\n")
    print("| Rank | Section | BM25 score | Vector score |\n|---|---|---|---|")
    for rank, i in enumerate(kw_rank, 1):
        print(f"| {rank} | {short(label(i))} | {kw[i]:.2f} | {vec[i]:.3f} |")

    print(f"\n## Step 3: reciprocal rank fusion\n\nRRF = 1/({r.RRF_K} + vector rank)"
          " + 1/(60 + keyword rank); a list the chunk is missing from adds 0.\n")
    fused = {}
    for ranked, name in ((vec_rank, "v"), (kw_rank, "k")):
        for rank, i in enumerate(ranked, 1):
            fused.setdefault(i, {})[name] = rank
    rows = []
    for i, ranks in fused.items():
        score = sum(1 / (r.RRF_K + x) for x in ranks.values())
        keep = vec[i] >= r.RELEVANCE_THRESHOLD or (
            "k" in ranks and vec[i] >= r.KEYWORD_MATCH_FLOOR)
        rows.append((score, i, ranks, keep))
    rows.sort(key=lambda row: row[0], reverse=True)
    print("| Fused rank | Section | Vector rank | Keyword rank | RRF score | Kept? |")
    print("|---|---|---|---|---|---|")
    for pos, (score, i, ranks, keep) in enumerate(rows, 1):
        calc = " + ".join(f"1/{r.RRF_K + x}" for x in ranks.values())
        why = "yes" if keep else f"no (vector {vec[i]:.2f} < {r.KEYWORD_MATCH_FLOOR})"
        print(f"| {pos} | {short(label(i))} | {ranks.get('v', '–')} | "
              f"{ranks.get('k', '–')} | {calc} = {score:.4f} | {why} |")

    candidates = [i for score, i, ranks, keep in rows if keep]
    rerank = {}
    if use_rerank:
        model = r.get_reranker()
        if model is not None:
            scores = model.predict(
                [(query, index.text_for_ranking(i, with_path)) for i in candidates])
            rerank = dict(zip(candidates, map(float, scores)))
            candidates.sort(key=lambda i: rerank[i], reverse=True)

    print("\n## Step 4: " + ("cross-encoder rerank" if rerank else
                              "no reranker (fused order kept)") + "\n")
    print("| Rank | Section | Rerank score | Fused rank | Sent to LLM |")
    print("|---|---|---|---|---|")
    fused_pos = {i: p for p, (_, i, _, _) in enumerate(rows, 1)}
    for pos, i in enumerate(candidates, 1):
        rs = f"{rerank[i]:.2f}" if rerank else "–"
        print(f"| {pos} | {short(label(i))} | {rs} | {fused_pos[i]} | "
              f"{'✅' if pos <= r.TOP_K else ''} |")

    print("\n## Step 5: final context for the LLM\n")
    for pos, i in enumerate(candidates[: r.TOP_K], 1):
        body = index.docs[i].page_content.strip().splitlines()
        body = " ".join(line for line in body if not line.startswith("#"))
        print(f"**[Source {pos}: {label(i)}]**  \n{short(body, 220)}\n")


if __name__ == "__main__":
    main()
