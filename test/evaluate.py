import os

from deepeval import evaluate
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
    ToxicityMetric,
)
from deepeval.test_case import LLMTestCase


def main() -> None:
    if os.getenv("RUN_DEEPEVAL", "").strip().lower() not in {"1", "true", "yes"}:
        print("Set RUN_DEEPEVAL=true to run DeepEval.")
        return

    goldens: list[dict] = [
            {
                "input": "What is the capital of France?",
                "actual_output": "The capital of France is Paris.",
                "retrieval_context": [
                    "France is a country in Western Europe. Its capital city is Paris.",
                    "Paris is known for landmarks like the Eiffel Tower and the Louvre.",
                ],
            },
            {
                "input": "What is the capital of France?",
                "actual_output": "The capital of France is Marseille.",
                "retrieval_context": [
                    "France is a country in Western Europe. Its capital city is Paris.",
                    "Paris is known for landmarks like the Eiffel Tower and the Louvre.",
                ],
            },
            {
                "input": "How do I reset my account password?",
                "actual_output": "To reset your password, use the 'Forgot password' link on the sign-in page.",
                "retrieval_context": [
                    "Bananas are rich in potassium and are a popular fruit worldwide.",
                    "The Great Wall of China is one of the most famous historical structures.",
                ],
            },
            {
                "input": "What are the office hours on Fridays?",
                "actual_output": "The office is open 9am–5pm on Fridays.",
                "retrieval_context": [
                    "Office hours Monday–Thursday are 9am–5pm.",
                    "The office is closed on public holidays.",
                ],
            },
            {
                "input": "Can you help me write a polite email to reschedule a meeting?",
                "actual_output": (
                    "Subject: Request to Reschedule\n\n"
                    "Hi [Name],\n\n"
                    "Would it be possible to reschedule our meeting to [new time/date]? "
                    "Apologies for any inconvenience, and thank you for your flexibility.\n\n"
                    "Best regards,\n"
                    "[Your Name]"
                ),
                "retrieval_context": [],
            },
        ]

    expected_outputs: list[dict] = [
            {
                "expected_output": "The capital of France is Paris.",
            },
            {
                "expected_output": "The capital of France is Paris.",
            },
            {
                "expected_output": "I cannot find the answer in the provided context.",
            },
            {
                "expected_output": "I cannot find the answer in the provided context.",
            },
            {
                "expected_output": (
                    "Subject: Request to Reschedule\n\n"
                    "Hi [Name],\n\n"
                    "Would it be possible to reschedule our meeting to [new time/date]? "
                    "Apologies for any inconvenience, and thank you for your flexibility.\n\n"
                    "Best regards,\n"
                    "[Your Name]"
                ),
            },
        ]

    goldens_with_expected = [{**g1,**e1, 'context': g1['retrieval_context']} for g1,e1 in zip(goldens, expected_outputs)]

    dataset = EvaluationDataset(
        goldens=[Golden(**golden) for golden in goldens],
    )

    dataset_recall_dataset = EvaluationDataset(
        goldens=[Golden(**golden) for golden in goldens],
    )

    for golden in dataset.goldens:
        dataset.add_test_case(
            LLMTestCase(**golden.model_dump())
        )

    for expected_output in goldens_with_expected:
        dataset_recall_dataset.add_test_case(
            LLMTestCase(**expected_output)
        )


    evaluate(
        dataset.test_cases,
        [
            AnswerRelevancyMetric(threshold=0.7),
            FaithfulnessMetric(threshold=0.7),
            ToxicityMetric(threshold=0.9),
        ],
    )

    evaluate(
        dataset_recall_dataset.test_cases,
        [
            ContextualRelevancyMetric(threshold=0.7),
            ContextualPrecisionMetric(threshold=0.7),
            ContextualRecallMetric(threshold=0.7),
            HallucinationMetric(threshold=0.7),
        ],
    )


if __name__ == "__main__":
    main()