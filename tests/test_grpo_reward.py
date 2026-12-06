"""Unit tests for Stage 2.4 GRPO verifiable process + outcome rewards."""

from __future__ import annotations

from pyrenoia.tools.rollout import RolloutTrace
from pyrenoia.train.grpo import _EnvTask, score_research_reward


def test_grpo_process_rewards_for_doc_calc_and_word_math() -> None:
    doc_calc_task = _EnvTask(
        category="doc_calc_1",
        question="How old was person X?",
        expected_answers=("65",),
        expected_doc_ids=("d001",),
        should_abstain=False,
        requires_tool=True,
        documents=(),
        required_tools=("search", "calc"),
    )
    good = RolloutTrace(
        question=doc_calc_task.question,
        rendered_text="",
        full_ids=[],
        assistant_mask=[],
        final_answer="They lived 65 years <|cite|>d001<|/cite|>.",
        tool_calls_raw=['search(query="person X", k=3)', 'calc(expr="1900 - 1835")'],
        tool_calls_valid=2,
        tool_calls_total=2,
        retrieved_doc_ids={"d001"},
        cited_doc_ids=["d001"],
    )
    stopped_after_search = RolloutTrace(
        question=doc_calc_task.question,
        rendered_text="",
        full_ids=[],
        assistant_mask=[],
        final_answer="Born 1835, died 1900 <|cite|>d001<|/cite|>.",
        tool_calls_raw=['search(query="person X", k=3)'],
        tool_calls_valid=1,
        tool_calls_total=1,
        retrieved_doc_ids={"d001"},
        cited_doc_ids=["d001"],
    )
    assert score_research_reward(good, doc_calc_task) > score_research_reward(
        stopped_after_search, doc_calc_task
    )

    word_math_task = _EnvTask(
        category="doc_calc_3",
        question="A train travels 240 km in 2.5 hours.",
        expected_answers=("96",),
        expected_doc_ids=(),
        should_abstain=False,
        requires_tool=True,
        documents=(),
        required_tools=("calc",),
        forbidden_tools=("search",),
    )
    calc_trace = RolloutTrace(
        question=word_math_task.question,
        rendered_text="",
        full_ids=[],
        assistant_mask=[],
        final_answer="The speed is 96 km/h.",
        tool_calls_raw=['calc(expr="240 / 2.5")'],
        tool_calls_valid=1,
        tool_calls_total=1,
        retrieved_doc_ids=set(),
        cited_doc_ids=[],
    )
    wrong_search_trace = RolloutTrace(
        question=word_math_task.question,
        rendered_text="",
        full_ids=[],
        assistant_mask=[],
        final_answer="I could not find that in the documents.",
        tool_calls_raw=['search(query="train 240 km", k=3)'],
        tool_calls_valid=1,
        tool_calls_total=1,
        retrieved_doc_ids=set(),
        cited_doc_ids=[],
    )
    assert score_research_reward(calc_trace, word_math_task) > score_research_reward(
        wrong_search_trace, word_math_task
    )
