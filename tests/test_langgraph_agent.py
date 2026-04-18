"""Tests for the LangGraph plan-and-promotions agent."""
from __future__ import annotations

from textwrap import dedent

import pytest

from memorycore_orchestrator.langgraph_agent import build_graph


def _stub_llm(prompt: str) -> str:
    """Deterministic stub that returns predictable responses based on prompt content."""
    if "PlanSmith" in prompt:
        return dedent(
            """
            # Plan: Grow Newsletter Subscribers

            1. Run a referral campaign – Track sign-ups per referral link.
            2. Launch weekly expert interviews – Monitor open rate and average read time.
            3. Offer a limited-time bonus – Measure conversions from the landing page.
            """
        ).strip()
    if "PromoSpark" in prompt:
        return dedent(
            """
            # Promo: Help Us Grow Together

            Spread the word! Share the newsletter with a friend and enjoy exclusive
            interviews plus a limited-time bonus. Join the campaign today!
            """
        ).strip()
    raise AssertionError(f"Unexpected prompt: {prompt[:80]}")


@pytest.fixture()
def graph():
    return build_graph(_stub_llm)


def test_graph_returns_plan_and_promotion(graph):
    result = graph.invoke({"objective": "Grow newsletter subscribers"})

    assert "Plan" in result["plan"]
    assert "Promo" in result["promotion"]


def test_graph_passes_plan_to_promoter(graph):
    prompts: list[str] = []

    def recording_llm(prompt: str) -> str:
        prompts.append(prompt)
        return _stub_llm(prompt)

    g = build_graph(recording_llm)
    g.invoke({"objective": "Grow newsletter subscribers"})

    assert len(prompts) == 2
    # Second prompt must embed the plan produced by the first node.
    assert "Plan" in prompts[1]


def test_graph_forwards_channel_to_promoter():
    captured: list[str] = []

    def capturing_llm(prompt: str) -> str:
        captured.append(prompt)
        return _stub_llm(prompt)

    graph = build_graph(capturing_llm)
    graph.invoke({"objective": "Launch product", "channel": "social media"})

    assert "social media" in captured[1]


def test_graph_uses_default_time_horizon(graph):
    result = graph.invoke({"objective": "Grow newsletter subscribers"})
    assert result["plan"]  # no KeyError and non-empty


def test_graph_includes_deliverables_when_provided():
    captured: list[str] = []

    def capturing_llm(prompt: str) -> str:
        captured.append(prompt)
        return _stub_llm(prompt)

    graph = build_graph(capturing_llm)
    graph.invoke({"objective": "Launch product", "deliverables": "landing page, blog post"})

    assert "landing page, blog post" in captured[0]
