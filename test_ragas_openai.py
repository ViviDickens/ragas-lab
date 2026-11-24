"""
RAGAS basics using OpenAI as evaluator LLM + embeddings.

Requires: OPENAI_API_KEY in your environment (or a .env file loaded
before running pytest, e.g. via python-dotenv / pytest-dotenv).

Install:
    pip install ragas datasets langchain-openai
"""

import os
import pytest
import math
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper


def test_faithfulness_and_relevancy_openai():
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not configured")

    evaluator_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
    evaluator_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

    data = {
        "question": ["¿Cuál es la capital de Argentina?"],
        "answer": ["La capital de Argentina es Buenos Aires."],
        "contexts": [["Buenos Aires es la capital de Argentina, ubicada en la región del Río de la Plata."]],
        "ground_truth": ["Buenos Aires"],
    }

    dataset = Dataset.from_dict(data)

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        raise_exceptions=True,
    )

    print(result)

    scores = result.to_pandas().iloc[0]
    assert all(math.isfinite(float(scores[k])) for k in ("faithfulness", "answer_relevancy"))
    assert scores["faithfulness"] > 0.8, "La respuesta no está bien sustentada en el contexto"
    assert scores["answer_relevancy"] > 0.7, "La respuesta no es suficientemente relevante a la pregunta"
