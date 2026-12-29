"""LangGraph workflow: one StateGraph, one shared typed state, conditional edges.

  prepare_data -> forecast -> alert -> [report] -> drift -> [retrain] -> finalize
  - report runs only for the daily bulletin or after a new significant alert (no pointless LLM calls)
  - if the forecast fails or no model exists, alert/report are skipped and drift still checks past forecasts
  - retrain runs only when the Drift Agent found an open drift event
Requires the `langgraph` package (requirements-agents.txt).
"""
from __future__ import annotations

from agentweather.agents.context import AgentContext
from agentweather.agents.runner import (END, ROUTE_TARGETS, ROUTES, build_nodes, run_sequential)
from agentweather.agents.state import AgentState
from agentweather.utils.exceptions import ConfigError


def build_graph(ctx: AgentContext):
    try:
        from langgraph.graph import END as LG_END, START, StateGraph
    except ImportError as exc:
        raise ConfigError("langgraph is not installed (pip install -r requirements-agents.txt)") from exc
    graph = StateGraph(AgentState)
    for name, node in build_nodes(ctx).items():
        graph.add_node(name, node)
    graph.add_edge(START, "prepare_data")
    for name, targets in ROUTE_TARGETS.items():
        graph.add_conditional_edges(name, ROUTES[name], {t: t for t in targets})
    graph.add_edge("finalize", LG_END)
    return graph.compile()


def run_workflow(ctx: AgentContext, state: AgentState, use_langgraph: bool = True) -> AgentState:
    if not use_langgraph:
        return run_sequential(ctx, state)
    return build_graph(ctx).invoke(state)


__all__ = ["build_graph", "run_workflow", "run_sequential", "END"]
