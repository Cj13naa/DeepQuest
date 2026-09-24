from __future__ import annotations

import json
from typing import Any

from ..run_context import EvidenceToolContext


def build_evidence_tool_functions(context: EvidenceToolContext) -> list[Any]:

    def search_finding_cards(queries: list[str]) -> str:
        """Search the frozen corpus with exactly two complementary English queries."""
        if context.search_result is None:
            if len(queries) != 2:
                raise ValueError("search_finding_cards requires exactly two queries")
            normalized = [query.strip() for query in queries]
            if any(not query for query in normalized):
                raise ValueError("search_finding_cards queries must be non-empty")
            if normalized[0].casefold() == normalized[1].casefold():
                raise ValueError("search_finding_cards queries must be different")

            merged: dict[str, Any] = {}
            routes: list[dict[str, Any]] = []
            for query in normalized:
                findings = context.retriever.search(query, context.top_n)
                route_ids: list[str] = []
                for item in findings:
                    # Keep the first card for each paper, while routing both
                    # query results to the deduplicated Finding Card ID.
                    selected = merged.setdefault(item.paper_id, item)
                    route_ids.append(selected.finding_id)
                routes.append({"query": query, "finding_ids": route_ids})

            context.search_result = {
                "queries": routes,
                "findings": [
                    {
                        "finding_id": item.finding_id,
                        "paper_id": item.paper_id,
                        "scientific_finding": item.scientific_finding,
                        "evidence_boundary": item.evidence_boundary,
                    }
                    for item in merged.values()
                ],
            }
            context.recorder.record("search_finding_cards", {"queries": normalized}, context.search_result)
        return json.dumps(context.search_result, ensure_ascii=False, indent=2)

    return [search_finding_cards]
