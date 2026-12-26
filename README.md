# RAGAS Lab

[![CI](https://github.com/ViviDickens/ragas-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/ViviDickens/ragas-lab/actions/workflows/tests.yml)

A focused AI quality engineering lab exploring RAG evaluation with two LLM judge providers.

| Variant | Judge | Embeddings |
| --- | --- | --- |
| OpenAI | gpt-4o-mini | text-embedding-3-small |
| Groq | llama-3.3-70b-versatile | Local sentence-transformers/all-MiniLM-L6-v2 |

Both variants measure faithfulness (grounding in retrieved context) and answer relevancy (alignment with the question). The sample asks about the capital of Argentina in Spanish. The thresholds are experimental: faithfulness > 0.8 and relevancy > 0.7.

## Setup

Python 3.11 is used in CI. The project targets the RAGAS 0.2 API.

```bash
git clone https://github.com/ViviDickens/ragas-lab.git
cd ragas-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -v
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`.

## Live evaluation

Set the corresponding environment variable in your shell before running:

```bash
export OPENAI_API_KEY="your-key"
python -m pytest test_ragas_openai.py -v -s

export GROQ_API_KEY="your-key"
python -m pytest test_ragas_groq.py -v -s
```

Never commit real keys. Live tests are skipped if their key is absent. Provider calls can incur charges or rate limits; the Groq variant also downloads an embedding model on first use.

## CI and limitations

GitHub Actions installs dependencies, checks dependency consistency, and runs pytest without provider secrets. Offline tests check the dataset contract and metric imports; they do not establish actual LLM evaluation quality. Live scores are model-dependent and may vary. This is an experiment, not a production benchmark.

## Related project

[RAG Evaluator](https://github.com/ViviDickens/rag_evaluator) — API-based orchestration of RAGAS, DeepEval and LangSmith.

**Author:** Viviana Pérez — SDET | QA Automation | AI Quality Engineering

## License

This project is licensed under the [MIT License](LICENSE).
