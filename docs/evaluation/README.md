# ShopEase: Ragas evaluation

Measures how well the chatbot finds the right sections and how good its answers are.

## Set up

From the project root, after the main [set up](../../README.md#set-up):

```
pip install -r eval/requirements-eval.txt
```

It uses the `GROQ_API_KEY` already in your `.env`.

## Run (from the project root)

| Command | What it does |
|---|---|
| `python eval/evaluate_rag.py --retrieval-only` | Compares vector search, hybrid, section labels and reranker. No LLM calls. |
| `python eval/evaluate_rag.py --limit 3 --name quick` | Quick check with the live models |
| `python eval/evaluate_rag.py` | Full run: 24 questions, about 130 Groq calls, 15 to 20 minutes |
| `python eval/evaluate_rag.py --metrics all` | Adds answer correctness and context precision (about 160 more calls) |
| `python eval/evaluate_rag.py --off rerank` | Same test with a technique off, saved separately so you can compare |

Results go to `eval/results/<run>/`: open `report.md` first; `scores.csv` opens in Excel.

**Groq limits.** Groq's [rate limits page](https://console.groq.com/docs/rate-limits) lists 10 requests a minute, 100 requests a day and 200K tokens a day for each of the two models; your account may differ (check Limits in the Groq console). The default run is sized to fit in one day. If a daily limit is reached, the script saves its work, and the same command continues the next day. `--metrics all` needs about three days at those limits.

## Metrics

| Metric | Question it answers | If it is low |
|---|---|---|
| Faithfulness | Are the answer's claims supported by the retrieved sections? | The model is making things up: tighten the prompt |
| Answer relevancy | Does the answer address the question? | Answers are vague, evasive or off the point |
| Context recall | Did retrieval find what the reference answer needs? | Retrieval misses sections: tune search or chunks |
| Answer correctness (optional) | Does the answer agree with the reference answer? | Wrong or missing facts |
| Context precision (optional) | Are useful sections ranked first? | Improve ranking |
| `id_context_recall`, `id_context_precision` | Same ideas, checked against the sections listed in the test set, with no LLM | As above |
| `mrr` | How high is the first needed section? (not a Ragas metric) | Improve ranking |

Reading the scores:
- `id_context_precision` cannot reach 1.0 here. The chatbot always takes up to 5 sections, and many questions have only 1 to 3 relevant ones. Compare it between runs.
- Answer relevancy is 0 when the judge calls an answer non-committal, which can happen to a correct "please contact support" reply.
- The judge is an LLM (`openai/gpt-oss-120b`, larger than the chatbot's 20b model) and makes mistakes. With 20 scored questions, treat small differences between runs as noise and read the weakest answers yourself.
- Ragas asks the judge three times per answer for relevancy; this script asks once to save calls.
- Out-of-scope questions are not scored by Ragas. The report counts how many were turned down, using a simple text check.

## Test set

`eval/testset.json` has 20 questions with reference answers (3 are follow-ups with chat history) and 4 out-of-scope questions. Claude wrote them from your knowledge base, so please check the reference answers. Add real customer questions as you collect them.

## Using another judge

`--judge-model` and `--judge-base-url` accept any OpenAI-compatible service. Put its key in `.env` as `JUDGE_API_KEY`.
