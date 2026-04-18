"""Simple LangGraph agent for the plan-and-promotions workflow.

The graph has two nodes that run sequentially:
  planner   – generates a markdown execution plan from an objective
  promoter  – generates promotional copy referencing the plan

An ``llm_complete`` callable is injected at build time so the graph can be
tested with a stub or driven by any real LLM backend.
"""
from __future__ import annotations

from textwrap import dedent
from typing import Callable, Optional, TypedDict

from langgraph.graph import END, StateGraph


class PlanState(TypedDict, total=False):
    objective: str
    audience: str
    channel: str
    tone: str
    time_horizon: str
    deliverables: str
    plan: str
    promotion: str


def build_graph(llm_complete: Callable[[str], str]):
    """Return a compiled LangGraph for the plan-and-promotions workflow.

    Parameters
    ----------
    llm_complete:
        Callable that accepts a prompt string and returns the model response.
    """

    def planning_node(state: PlanState) -> dict:
        deliverables_line = (
            f"Key deliverables to highlight: {state['deliverables']}."
            if state.get("deliverables")
            else ""
        )
        prompt = dedent(
            f"""
            You are PlanSmith, a meticulous project planner. Produce a concise
            execution plan for the objective below. The plan must contain a short
            headline followed by three to five numbered steps. Each step should
            include a success metric.

            Objective: {state['objective']}
            Planning horizon: {state.get('time_horizon', 'two weeks')}
            {deliverables_line}

            Return the plan as markdown.
            """
        ).strip()
        return {"plan": llm_complete(prompt)}

    def promotions_node(state: PlanState) -> dict:
        channel = state.get("channel", "email")
        audience = state.get("audience", "existing customers")
        tone = state.get("tone", "enthusiastic")
        prompt = dedent(
            f"""
            You are PromoSpark, a marketing specialist. Craft a short {channel}
            announcement aimed at {audience} with a {tone} tone. Reference the plan
            summary below and include a clear call to action.

            Plan summary:
            {state['plan']}

            Return the announcement as markdown with a title and a short body paragraph.
            """
        ).strip()
        return {"promotion": llm_complete(prompt)}

    graph = StateGraph(PlanState)
    graph.add_node("planner", planning_node)
    graph.add_node("promoter", promotions_node)
    graph.set_entry_point("planner")
    graph.add_edge("planner", "promoter")
    graph.add_edge("promoter", END)
    return graph.compile()


class AnthropicLLMClient:
    """Thin Anthropic SDK wrapper that satisfies the ``llm_complete`` callable contract."""

    def __init__(self, model: str = "claude-sonnet-4-6", max_tokens: int = 1024):
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError(
                "The anthropic package is required. Install it via `pip install anthropic`."
            ) from exc
        self._client = Anthropic()
        self._model = model
        self._max_tokens = max_tokens

    def __call__(self, prompt: str) -> str:
        message = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text


__all__ = ["PlanState", "build_graph", "AnthropicLLMClient"]
