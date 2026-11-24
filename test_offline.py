from ragas import EvaluationDataset, SingleTurnSample
from ragas.metrics import faithfulness, answer_relevancy

def test_ragas_sample_contract():
    sample = SingleTurnSample(
        user_input="What is the capital of Argentina?",
        response="Buenos Aires.",
        retrieved_contexts=["Buenos Aires is the capital of Argentina."],
        reference="Buenos Aires",
    )
    dataset = EvaluationDataset(samples=[sample])
    assert len(dataset.samples) == 1
    assert dataset.samples[0].reference == "Buenos Aires"
    assert dataset.samples[0].retrieved_contexts

def test_metric_names():
    assert faithfulness.name == "faithfulness"
    assert answer_relevancy.name == "answer_relevancy"
