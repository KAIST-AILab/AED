from __future__ import annotations

import pytest

from src.catalog import (
    CategoryPathResolutionError,
    category_alias_map,
    resolve_category_from_path,
    resolve_category_paths_or_raise,
    resolve_category_slug,
)
from src.ued_teacher import UEDConfig, UEDTeacher


CATALOG = {
    "apps": [
        {"category_name": "Shopping"},
        {"category_name": "Maps & Navigation"},
        {"category_name": "Food & Drink"},
        {"category_name": "Travel & Local"},
        {"category_name": "Health & Fitness"},
    ]
}


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("shopping", "shopping"),
        ("Maps & Navigation", "maps_and_navigation"),
        ("maps", "maps_and_navigation"),
        ("food", "food_and_drink"),
        ("travel", "travel_and_local"),
        ("health", "health_and_fitness"),
    ],
)
def test_category_aliases_resolve_to_catalog_slugs(alias, canonical):
    assert resolve_category_slug(CATALOG, alias) == canonical


def test_alias_map_contains_every_legacy_pool_directory():
    aliases = category_alias_map(CATALOG)
    assert aliases["maps"] == "maps_and_navigation"
    assert aliases["food"] == "food_and_drink"
    assert aliases["travel"] == "travel_and_local"
    assert aliases["health"] == "health_and_fitness"


def test_category_path_accepts_legacy_or_nested_canonical_layouts():
    assert resolve_category_from_path(
        CATALOG, ("maps", "g0", "atlas_go")
    ) == "maps_and_navigation"
    assert resolve_category_from_path(
        CATALOG, ("maps", "g0", "maps_and_navigation", "atlas_go")
    ) == "maps_and_navigation"


def test_category_path_rejects_orphans_and_conflicts():
    with pytest.raises(KeyError, match="no catalog category"):
        resolve_category_from_path(CATALOG, ("unknown", "g0", "app"))
    with pytest.raises(ValueError, match="conflicting"):
        resolve_category_from_path(CATALOG, ("food", "travel", "app"))


def test_category_path_preflight_reports_every_failure_at_once():
    entries = [
        ("/pool/maps/g0/good", ("maps", "g0", "good")),
        ("/pool/unknown/g0/orphan", ("unknown", "g0", "orphan")),
        ("/pool/food/travel/conflict", ("food", "travel", "conflict")),
    ]

    with pytest.raises(CategoryPathResolutionError) as raised:
        resolve_category_paths_or_raise(
            CATALOG,
            entries,
            context="test environment-pool scan",
        )

    message = str(raised.value)
    assert "test environment-pool scan: 2 path(s)" in message
    assert "/pool/unknown/g0/orphan" in message
    assert "no catalog category" in message
    assert "/pool/food/travel/conflict" in message
    assert "conflicting catalog categories" in message


def test_category_path_preflight_preserves_successful_scan_order():
    assert resolve_category_paths_or_raise(
        CATALOG,
        [
            ("map", ("maps", "g0", "map")),
            ("shop", ("shopping", "g0", "shop")),
            ("health", ("health", "g0", "health")),
        ],
        context="test environment-pool scan",
    ) == ["maps_and_navigation", "shopping", "health_and_fitness"]


def test_teacher_canonicalizes_alias_and_rejects_unknown_category():
    teacher = UEDTeacher(CATALOG, UEDConfig())
    teacher.register_env(
        env_id="legacy-map",
        category="maps",
        difficulty={"max_task_path": 4},
        ui_structure_path="/tmp/legacy-map/ui_structure.json",
    )
    assert teacher.buffer["legacy-map"].category == "maps_and_navigation"

    with pytest.raises(KeyError, match="no category alias"):
        teacher.register_env(
            env_id="orphan",
            category="unknown",
            difficulty={"max_task_path": 4},
            ui_structure_path="/tmp/orphan/ui_structure.json",
        )
