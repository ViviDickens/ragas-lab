"""
RAGAS basics using Groq (Llama) as evaluator LLM.

Groq doesn't serve an embeddings endpoint, so embeddings run locally
via sentence-transformers (free, no extra API key, no version clash
with RAGAS/LangChain — that's exactly the conflict that broke the
Gemini setup).

Requires: GROQ_API_KEY in your environment.

Install:
    pip install ragas datasets langchain-groq langchain-huggingface sentence-transformers
"""

import os
import pytest
import math
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from datasets import Dataset
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper


def test_faithfulness_and_relevancy_groq():
    if not os.environ.get("GROQ_API_KEY"):
        pytest.skip("GROQ_API_KEY is not configured")

    evaluator_llm = LangchainLLMWrapper(ChatGroq(model="llama-3.3-70b-versatile"))
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    )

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
