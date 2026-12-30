# ShopEase Support Assistant

A customer support chatbot for a fictional Indian e-commerce store. It searches a Markdown knowledge base for the right sections and uses an LLM on Groq to write the answer, with sources.

![An answer with its sources](docs/screenshots/answer.png)

## Features

- Hybrid search (keyword and vector), cross-encoder reranking, multi-query expansion and section labels
- Conversation memory, so follow-up questions keep their context
- Small talk, clarifying questions, and a support handoff when the knowledge base has no answer
- Streamlit chat interface with live progress, source cards, suggested questions and chat download
- Ragas evaluation with a 24-question test set

## Set up

You need Python 3.12 and a [Groq API key](https://console.groq.com/keys).

```
python -m venv venv
venv\Scripts\activate          # macOS or Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env         # macOS or Linux: cp .env.example .env
```

Put your key in `.env`, then build the search index once and start the app:

```
python -m src.vector_store_v2
streamlit run app.py
```

The first run downloads the embedding and reranker models from Hugging Face.

To rebuild the index after editing the knowledge base, delete the `chroma_db/` folder first. Otherwise every section is stored twice.

## Layout

| Path | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `src/rag_chain.py` | Retrieval, reranking, memory and answer generation |
| `src/vector_store_v2.py` | Builds the search index in `chroma_db/` |
| `src/section_chunker.py`, `src/loader.py`, `src/llm.py` | Splitting, loading and the Groq model |
| `src/chunker.py`, `src/embeddings.py`, `src/vector_store.py` | First version of the index, not used by the app |
| `knowledge_base/` | The support knowledge base |
| `explain_retrieval.py` | Prints each retrieval step for a question |
| `eval/` | Evaluation script and test set |
| `docs/` | [Retrieval walkthrough](docs/retrieval-walkthrough.md), [evaluation guide](docs/evaluation/README.md) and [baseline results](docs/evaluation/report.md) |

## Settings

Set any of these to `0` in `.env` to turn a technique off, or use **Advanced retrieval** in the sidebar: `SHOPEASE_HYBRID`, `SHOPEASE_RERANK`, `SHOPEASE_MULTI_QUERY`, `SHOPEASE_CONTEXT_HEADERS`.
