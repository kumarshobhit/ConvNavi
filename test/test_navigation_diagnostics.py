import ast
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


def load_navigation_functions(names, **namespace):
    source = ast.parse((Path(__file__).resolve().parents[1] / "main.py").read_text())
    functions = [
        node for node in source.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    module = ast.Module(body=functions, type_ignores=[])
    exec(compile(module, "main.py", "exec"), namespace)
    return namespace


def test_filter_trace_preserves_results_and_identifies_eliminating_field():
    namespace = load_navigation_functions(
        {"apply_structured_filters", "_normalize_bool_like", "_normalize_text_like"},
        pd=pd, np=np, re=re,
    )
    frame = pd.DataFrame([
        {"name": "Aya's Cafe", "category": "Restaurants, Greek", "price_level": "$$"},
        {"name": "Greek Cafe", "category": "Cafes, Greek", "price_level": "$"},
    ])
    constraints = {"category": "Cafes", "cuisine": "Greek", "price_level": "$$"}
    trace = []
    apply_filters = namespace["apply_structured_filters"]
    plain = apply_filters(frame, constraints, (39.95, -75.15))
    traced = apply_filters(frame, constraints, (39.95, -75.15), filter_trace=trace)

    pd.testing.assert_frame_equal(plain, traced)
    counts = {stage["field"]: stage["remaining"] for stage in trace}
    assert counts["input"] == 2
    assert counts["category"] == 1
    assert counts["cuisine"] == 1
    assert counts["price_level"] == 0
    assert counts["parking"] == 0
    assert frame.shape[0] == 2


def test_amenity_extraction_and_strict_wifi_filter():
    namespace = load_navigation_functions(
        {"_parse_attributes", "_normalize_bool_like", "_normalize_text_like",
         "_extract_attribute", "_with_derived_poi_columns", "apply_structured_filters"},
        ast=ast, pd=pd, np=np, re=re,
    )
    original = pd.DataFrame([
        {"name": "A", "attributes": {"WiFi": "u'free'", "OutdoorSeating": "True", "GoodForKids": "False"}},
        {"name": "B", "attributes": "{'WiFi': \"'no'\", 'OutdoorSeating': 'False'}"},
        {"name": "C", "attributes": {}},
    ])
    frame = namespace["_with_derived_poi_columns"](original)
    assert frame["wifi"].tolist()[:2] == ["free", "no"]
    assert pd.isna(frame["wifi"].iloc[2])
    assert frame["has_outdoor_seating"].tolist() == [True, False, None]
    assert frame["good_for_kids"].tolist() == [False, None, None]
    assert "wifi" not in original
    apply_filters = namespace["apply_structured_filters"]
    assert apply_filters(frame, {"wifi": "free"}, (0, 0))["name"].tolist() == ["A"]
    assert apply_filters(frame, {"wifi": "no"}, (0, 0))["name"].tolist() == ["B"]
    assert apply_filters(frame, {"good_for_kids": True}, (0, 0)).empty
    assert apply_filters(frame, {"has_outdoor_seating": False}, (0, 0))["name"].tolist() == ["B"]


@pytest.mark.parametrize("enabled", [False, True])
def test_refine_diagnostics_are_opt_in(monkeypatch, enabled):
    monkeypatch.setenv("NAV_DIAGNOSTICS", "1" if enabled else "0")
    fields = ["category", "cuisine"]
    frame = pd.DataFrame([{"name": "Greek Cafe", "category": "Cafes"}])
    session = SimpleNamespace(
        poi_constraints={},
        user_context=SimpleNamespace(
            preferences=SimpleNamespace(poi=SimpleNamespace(category=None, cuisine=None)),
        ),
        get_history=lambda: "[]",
    )

    def fill_constraints(**kwargs):
        if kwargs["diagnostics"] is not None:
            kwargs["diagnostics"]["retrieved_memory"] = [{"summary": "Greek food"}]
        return {**kwargs["constraints"], "cuisine": "Greek"}, 0, 0

    def apply_filters(frame, constraints, location, filter_trace=None):
        if filter_trace is not None:
            filter_trace.append({"field": "input", "remaining": len(frame)})
        return frame

    namespace = load_navigation_functions(
        {"_handle_poi_refine"}, os=os,
        parse_query_to_constraints=lambda *args, **kwargs: ({"category": "Cafes"}, 0, 0),
        fill_missing_constraints_with_memory=fill_constraints,
        apply_structured_filters=apply_filters,
        retrieve_top_k_semantically=lambda *args, **kwargs: frame,
        generate_recommendation=lambda *args, **kwargs: ("Greek Cafe", 0, 0),
        _finalize_turn=lambda *args: None,
        _build_return_dict=lambda response, pois, *args, **kwargs: {
            "response": response, "retrieved_pois": pois, **kwargs,
        },
        clean_json=lambda value: value,
        get_llm_diagnostics=lambda: [{"response_model": "gpt-4o-test"}],
        POI_CONSTRAINT_FIELDS=fields, POI_OUTPUT_COLUMNS=["name", "category"],
        NAV_MEMORY_BACKEND="faiss", USE_MEMORY=True, NAV_MEMORY_TOP_K=7,
        EMBEDDING_DEVICE="cpu", top_k=3,
    )
    result = namespace["_handle_poi_refine"](
        "Find a cafe", session, (39.95, -75.15), None, frame,
        "gpt-4o", 1, "[]", 0, 0,
    )

    assert len(result["retrieved_pois"]) == 1
    assert ("diagnostics" in result) == enabled
    if enabled:
        diagnostics = result["diagnostics"]
        assert diagnostics["parsed_constraints"] == {"category": "Cafes"}
        assert diagnostics["filled_constraints"]["cuisine"] == "Greek"
        assert diagnostics["retrieved_memory"] == [{"summary": "Greek food"}]
        assert diagnostics["filter_counts"] == [{"field": "input", "remaining": 1}]
        assert diagnostics["llm_calls"][0]["response_model"] == "gpt-4o-test"