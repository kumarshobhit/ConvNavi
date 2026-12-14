import os

import pandas as pd

os.environ.setdefault("LLM_MODEL", "gpt-4o")

from main import apply_kv_entries_to_constraints, apply_structured_filters, _with_derived_poi_columns
from models import POIPreferences


def test_kv_cuisine_preferences_match_any_listed_cuisine():
    constraints = apply_kv_entries_to_constraints(
        {"category": "cafe"},
        [{"key": "User_cuisine_preference", "value": "Italian, French"}],
    )
    pois = pd.DataFrame(
        [
            {"name": "Italian Cafe", "category": "Cafes, Italian", "rating": 4.5},
            {"name": "French Cafe", "category": "Cafes, French", "rating": 4.5},
            {"name": "Greek Cafe", "category": "Cafes, Greek", "rating": 4.5},
        ]
    )

    filtered = apply_structured_filters(pois, constraints, user_location=None)

    assert constraints["cuisine"] == ["Italian", "French"]
    assert filtered["name"].tolist() == ["Italian Cafe", "French Cafe"]


def test_wifi_derived_filtered_and_preserved_in_preferences():
    pois = _with_derived_poi_columns(pd.DataFrame([
        {"name": "Free Cafe", "category": "Cafes", "attributes": {"WiFi": "u'free'"}},
        {"name": "Paid Cafe", "category": "Cafes", "attributes": {"WiFi": "u'paid'"}},
        {"name": "Unknown Cafe", "category": "Cafes", "attributes": {}},
    ]))
    filtered = apply_structured_filters(pois, {"wifi": "free"}, user_location=None)
    assert filtered["name"].tolist() == ["Free Cafe"]
    assert POIPreferences(wifi="free", cuisine=["Italian", "French"]).wifi == "free"


def test_kv_wifi_and_existing_field_precedence():
    entries = [{"key": key, "value": value, "holder": "omar"} for key, value in (
        ("User_rating_preference", "4.5"), ("User_wifi_preference", "free"),
        ("User_outdoor_seating_preference", "true"), ("User_good_for_kids_preference", "false"),
        ("User_parking_preference", "available"),
    )]
    result = apply_kv_entries_to_constraints({"rating": 4.0, "good_for_kids": True}, entries)
    assert result["rating"] == 4.0 and result["good_for_kids"] is True
    assert result["wifi"] == "free" and result["parking"] == "available"
    assert "has_outdoor_seating" not in result
    assert "rating" not in apply_kv_entries_to_constraints({}, entries)