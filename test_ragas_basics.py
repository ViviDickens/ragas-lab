from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from datasets import Dataset
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper


def test_faithfulness_and_relevancy_basic():
    evaluator_llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model="gemini-2.5-flash"))
    evaluator_embeddings = LangchainEmbeddingsWrapper(GoogleGenerativeAIEmbeddings(model="models/embedding-001"))

    data = {
        "question": ["¿Cuál es la capital de Argentina?"],
        "answer": ["La capital de Argentina es Buenos Aires."],
        "contexts": [["Buenos Aires es la capital de Argentina, ubicada en la región del Río de la Plata."]],
        "ground_truth": ["Buenos Aires"]
    }

    dataset = Dataset.from_dict(data)

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        raise_exceptions=True
    )

    print(result)

    assert result["faithfulness"] > 0.8, "La respuesta no está bien sustentada en el contexto"
    assert result["answer_relevancy"] > 0.7, "La respuesta no es suficientemente relevante a la pregunta"