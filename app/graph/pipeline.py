"""
LangGraph Pipeline

Builds the exact workflow described in the assignment:

  START
    │
    ▼
  [Segregator Agent]   ← classifies every page into a document type
    │
    ├──────────────────┬──────────────────┐
    ▼                  ▼                  ▼
  [ID Agent]  [Discharge Summary]  [Itemized Bill]    ← run in parallel
    │                  │                  │
    └──────────────────┴──────────────────┘
                       │
                       ▼
                  [Aggregator]
                       │
                       ▼
                      END
"""

from __future__ import annotations

import asyncio
from typing import Any

from langgraph.graph import StateGraph, END

from app.agents.segregator import segregator_agent
from app.agents.id_agent import id_agent
from app.agents.discharge_agent import discharge_summary_agent
from app.agents.itemized_bill_agent import itemized_bill_agent
from app.agents.aggregator import aggregator
from app.state import ClaimState


# ---------------------------------------------------------------------------
# Parallel extraction wrapper
# ---------------------------------------------------------------------------

async def parallel_extraction(state: ClaimState) -> ClaimState:
    """
    Runs all three extraction agents concurrently, then merges their results.
    LangGraph doesn't natively support fan-out for async nodes in all versions,
    so we implement the fan-out manually here.
    """
    id_task = id_agent(state)
    discharge_task = discharge_summary_agent(state)
    bill_task = itemized_bill_agent(state)

    id_result, discharge_result, bill_result = await asyncio.gather(
        id_task, discharge_task, bill_task
    )

    # Merge extracted_data from all three agents
    merged_extracted: dict[str, Any] = {}
    merged_extracted.update(id_result.get("extracted_data", {}))
    merged_extracted.update(discharge_result.get("extracted_data", {}))
    merged_extracted.update(bill_result.get("extracted_data", {}))

    # Merge errors
    merged_errors: list[str] = list(state.get("errors", []))
    for r in (id_result, discharge_result, bill_result):
        merged_errors.extend(r.get("errors", []))

    return {
        **state,
        "extracted_data": merged_extracted,
        "errors": merged_errors,
    }


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_pipeline() -> StateGraph:
    """
    Compile and return the LangGraph StateGraph for claim processing.
    """
    graph = StateGraph(ClaimState)

    # Add nodes
    graph.add_node("segregator", segregator_agent)
    graph.add_node("extraction", parallel_extraction)   # fan-out inside
    graph.add_node("aggregator", aggregator)

    # Wire edges
    graph.set_entry_point("segregator")
    graph.add_edge("segregator", "extraction")
    graph.add_edge("extraction", "aggregator")
    graph.add_edge("aggregator", END)

    return graph.compile()
