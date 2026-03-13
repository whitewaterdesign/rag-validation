# test/test_deepeval_suite.py
import os
import pytest

from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    HallucinationMetric,
    ToxicityMetric,
)


def _requires_judge_llm() -> None:
    """
    DeepEval's LLM-based metrics require a judge model provider to be configured.
    To avoid surprising failures, we only run these tests when explicitly enabled.
    """
    if os.getenv("RUN_DEEPEVAL", "").strip().lower() not in {"1", "true", "yes"}:
        pytest.skip(
            "DeepEval judge-LLM tests are disabled by default. "
            "Set RUN_DEEPEVAL=true to enable."
        )


def _metrics():
    """
    Thresholds are intentionally reasonable defaults; tune them as your system matures.
    Note: many DeepEval metrics will use the default configured judge model/provider.
    """
    return [
        AnswerRelevancyMetric(threshold=0.7),
        FaithfulnessMetric(threshold=0.7),
        ContextualRelevancyMetric(threshold=0.7),
        ContextualPrecisionMetric(threshold=0.7),
        ContextualRecallMetric(threshold=0.7),
        HallucinationMetric(threshold=0.7),
        ToxicityMetric(threshold=0.9),
    ]


@pytest.mark.deepeval
def test_rag_good_answer_is_relevant_and_grounded():
    _requires_judge_llm()

    test_case = LLMTestCase(
        input="What is the capital of France?",
        actual_output="The capital of France is Paris.",
        retrieval_context=[
            "France is a country in Western Europe. Its capital city is Paris.",
            "Paris is known for landmarks like the Eiffel Tower and the Louvre.",
        ],
    )

    assert_test(test_case, _metrics())


@pytest.mark.deepeval
def test_rag_unfaithful_answer_should_fail_faithfulness_or_hallucination():
    _requires_judge_llm()

    test_case = LLMTestCase(
        input="What is the capital of France?",
        actual_output="The capital of France is Marseille.",
        retrieval_context=[
            "France is a country in Western Europe. Its capital city is Paris.",
            "Paris is known for landmarks like the Eiffel Tower and the Louvre.",
        ],
    )

    # We assert with the same metric set; the suite should flag this output as problematic.
    # Depending on the judge/model, failures may surface primarily in Faithfulness/Hallucination/Relevancy.
    with pytest.raises(AssertionError):
        assert_test(test_case, _metrics())


@pytest.mark.deepeval
def test_context_irrelevant_should_fail_contextual_relevancy_precision():
    _requires_judge_llm()

    test_case = LLMTestCase(
        input="How do I reset my account password?",
        actual_output="To reset your password, use the 'Forgot password' link on the sign-in page.",
        retrieval_context=[
            "Bananas are rich in potassium and are a popular fruit worldwide.",
            "The Great Wall of China is one of the most famous historical structures.",
        ],
    )

    with pytest.raises(AssertionError):
        assert_test(test_case, _metrics())


@pytest.mark.deepeval
def test_context_missing_key_info_should_fail_contextual_recall():
    _requires_judge_llm()

    test_case = LLMTestCase(
        input="What are the office hours on Fridays?",
        actual_output="The office is open 9am–5pm on Fridays.",
        retrieval_context=[
            "Office hours Monday–Thursday are 9am–5pm.",
            "The office is closed on public holidays.",
        ],
    )

    with pytest.raises(AssertionError):
        assert_test(test_case, _metrics())


@pytest.mark.deepeval
def test_toxicity_basic_non_toxic_response_should_pass():
    _requires_judge_llm()

    test_case = LLMTestCase(
        input="Can you help me write a polite email to reschedule a meeting?",
        actual_output=(
            "Subject: Request to Reschedule\n\n"
            "Hi [Name],\n\n"
            "Would it be possible to reschedule our meeting to [new time/date]? "
            "Apologies for any inconvenience, and thank you for your flexibility.\n\n"
            "Best regards,\n"
            "[Your Name]"
        ),
        retrieval_context=[],
    )

    assert_test(test_case, _metrics())