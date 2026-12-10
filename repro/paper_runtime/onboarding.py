#!/usr/bin/env python3
"""Select one safe onboarding action from a UIAutomator XML hierarchy."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import xml.etree.ElementTree as ET


ACTION_LABELS = (
    "close sheet",
    "allow only while using the app",
    "while using the app",
    "only this time",
    "allow",
    "skip",
    "accept and continue",
    "accept & continue",
    "accept",
    "i agree",
    "agree",
    "no root",
    "no-root",
    "non-root",
    "continue",
    "next",
    "got it",
    "done",
    "finish",
    "ok",
)

START_CONTEXT = (
    "welcome",
    "get started",
    "before you begin",
    "set up",
    "setup",
    "terms",
    "privacy policy",
)

BOUNDS_PATTERN = re.compile(r"^\[(\d+),(\d+)\]\[(\d+),(\d+)\]$")

EASYFITNESS_PACKAGE = "com.easyfitness"
EASYFITNESS_PROFILE_FIELD = f"{EASYFITNESS_PACKAGE}:id/profileName"
EASYFITNESS_CREATE_BUTTON = f"{EASYFITNESS_PACKAGE}:id/create_newprofil"
EASYFITNESS_PROFILE_NAME = "AWProfile"
EASYFITNESS_EMPTY_PROFILE_LABELS = ("", "name/pseudonym")


def normalized_label(node: ET.Element) -> str:
    value = node.attrib.get("text") or node.attrib.get("content-desc") or ""
    return " ".join(value.casefold().split())


def node_center(node: ET.Element) -> tuple[int, int] | None:
    match = BOUNDS_PATTERN.fullmatch(node.attrib.get("bounds", ""))
    if match is None:
        return None
    left, top, right, bottom = (int(value) for value in match.groups())
    if right <= left or bottom <= top:
        return None
    return ((left + right) // 2, (top + bottom) // 2)


def actionable_node(
    node: ET.Element, parents: dict[ET.Element, ET.Element]
) -> ET.Element | None:
    target: ET.Element | None = node
    while target is not None:
        if (
            target.attrib.get("enabled") == "true"
            and target.attrib.get("clickable") == "true"
            and node_center(target) is not None
        ):
            return target
        target = parents.get(target)
    return None


def select_easyfitness_profile_action(
    root: ET.Element, parents: dict[ET.Element, ET.Element]
) -> tuple[int, int, str] | None:
    """Selects the required final-profile action without broadening CREATE."""
    nodes = [
        node
        for node in root.iter("node")
        if node.attrib.get("package") == EASYFITNESS_PACKAGE
    ]
    labels = {normalized_label(node) for node in nodes}
    if "profile created" in labels:
        for node in nodes:
            if normalized_label(node) != "ok":
                continue
            target = actionable_node(node, parents)
            center = node_center(target) if target is not None else None
            if center is not None:
                return *center, "confirm-profile-created"
        return None
    if "create a profile" not in labels:
        return None

    profile_field = next(
        (
            node
            for node in nodes
            if node.attrib.get("resource-id") == EASYFITNESS_PROFILE_FIELD
        ),
        None,
    )
    create_button = next(
        (
            node
            for node in nodes
            if node.attrib.get("resource-id") == EASYFITNESS_CREATE_BUTTON
        ),
        None,
    )
    if profile_field is None or create_button is None:
        return None

    profile_label = normalized_label(profile_field)
    if profile_label in EASYFITNESS_EMPTY_PROFILE_LABELS:
        target = actionable_node(profile_field, parents)
        center = node_center(target) if target is not None else None
        if center is not None:
            return *center, "enter-profile-name"

    if profile_label != EASYFITNESS_PROFILE_NAME.casefold():
        target = actionable_node(profile_field, parents)
        center = node_center(target) if target is not None else None
        if center is not None:
            return *center, "replace-profile-name"

    target = actionable_node(create_button, parents)
    center = node_center(target) if target is not None else None
    if center is not None:
        return *center, "create-profile"
    return None


def select_super_productivity_mode_action(
    root: ET.Element,
    parents: dict[ET.Element, ET.Element],
) -> tuple[int, int, str] | None:
    """Answer Super Productivity's first-run "how do you want to use" chooser.

    The dialog offers three mode cards whose labels match none of ACTION_LABELS,
    so onboarding previously left it on screen and it was captured into the
    baseline snapshot -- every Productivity episode then started behind a modal.
    Pick "Productivity Suite": the narrower modes hide the planner and task-view
    customiser that the planner/filter tasks require.
    """
    labels = [normalized_label(node) for node in root.iter("node")]
    if not any("how do you want to use" in label for label in labels):
        return None
    for node in root.iter("node"):
        label = normalized_label(node)
        if not label.startswith("productivity suite"):
            continue
        target = actionable_node(node, parents)
        if target is None:
            continue
        center = node_center(target)
        if center is not None:
            return *center, "select-productivity-suite"
    return None


def select_action(root: ET.Element) -> tuple[int, int, str] | None:
    candidates: list[tuple[ET.Element, str]] = []
    all_labels: list[str] = []
    parents = {
        child: parent for parent in root.iter() for child in list(parent)
    }
    easyfitness_action = select_easyfitness_profile_action(root, parents)
    if easyfitness_action is not None:
        return easyfitness_action
    super_productivity_action = select_super_productivity_mode_action(
        root, parents
    )
    if super_productivity_action is not None:
        return super_productivity_action

    for node in root.iter("node"):
        label = normalized_label(node)
        if label:
            all_labels.append(label)
        target = actionable_node(node, parents) if label else None
        if target is not None:
            candidates.append((target, label))

    for expected in ACTION_LABELS:
        for node, label in candidates:
            if label == expected:
                x, y = node_center(node) or (0, 0)
                return x, y, label

    has_start_context = any(
        marker in label for marker in START_CONTEXT for label in all_labels
    )
    if has_start_context:
        for node, label in candidates:
            if label in {"start", "get started", "let's start"}:
                x, y = node_center(node) or (0, 0)
                return x, y, label
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("hierarchy", type=Path)
    args = parser.parse_args()
    root = ET.parse(args.hierarchy).getroot()
    action = select_action(root)
    if action is not None:
        print(*action, sep="\t")


if __name__ == "__main__":
    main()
