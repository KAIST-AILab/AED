"""Semantic verifier for planner output.

The planner LLM is told (via ``prompts/planner_prompt.txt``) to make
every element's ``label`` honestly match its ``target`` page. That is
a rule we cannot enforce from structure alone — "Library settings →
library_home" is well-formed YAML but semantically a lie. This module
runs a second LLM pass (an "LLM judge") that looks at the full page
graph and flags every mismatched element, so the planner can be
re-prompted with concrete feedback or the app can be rejected
outright.

The verifier is intentionally text-only (no screenshots) so it runs
before rendering and costs exactly one LLM call per app. The rubric
lives in ``prompts/verifier_prompt.txt``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any

from .config_loader import AppConfig
from .llm_client import LLMClient, make_client


@dataclass
class Mismatch:
    page_id: str
    element_id: str
    label: str
    target_page: str
    issue: str
    suggested_fix: str
    severity: str = "critical"

    def to_dict(self) -> dict[str, str]:
        return {
            "page_id": self.page_id,
            "element_id": self.element_id,
            "label": self.label,
            "target_page": self.target_page,
            "issue": self.issue,
            "suggested_fix": self.suggested_fix,
            "severity": self.severity,
        }


@dataclass
class VerifierReport:
    verdict: str  # "pass" | "fail" | "unknown"
    mismatches: list[Mismatch] = field(default_factory=list)
    raw_response: str = ""
    parse_error: str = ""  # populated when verdict is "unknown"

    @property
    def passed(self) -> bool:
        return self.verdict == "pass" and not self.mismatches

    @property
    def is_unknown(self) -> bool:
        """True when the judge LLM output could not be parsed. The
        caller should not retry (re-prompting the planner won't fix a
        flaky judge) and downstream consumers may want to filter these
        levels out of their curriculum."""
        return self.verdict == "unknown"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "verdict": self.verdict,
            "mismatches": [m.to_dict() for m in self.mismatches],
        }
        if self.parse_error:
            out["parse_error"] = self.parse_error
        return out

    def format_feedback(self) -> str:
        """Human-readable bullet list for re-prompting the planner."""
        if self.passed:
            return "(no mismatches)"
        lines = []
        for m in self.mismatches:
            lines.append(
                f"- page `{m.page_id}` element `{m.element_id}` "
                f"labelled \"{m.label}\" → target `{m.target_page}`: "
                f"{m.issue}  (fix: {m.suggested_fix})"
            )
        return "\n".join(lines)


# ── Graph → prompt block ─────────────────────────────────────────────

def _format_graph_block(cfg: AppConfig) -> str:
    """Render the whole page graph as a compact text block the verifier
    LLM can read without cross-referencing ids."""
    pages = cfg.pages
    lines: list[str] = []
    for pid, pdata in pages.items():
        name = pdata.get("name", pid)
        role = pdata.get("role", "")
        lines.append(f"[{pid}] name=\"{name}\"  role=\"{role}\"")
        elements = pdata.get("elements", [])
        if not elements:
            lines.append("    (no elements)")
            continue
        for el in elements:
            el_id = el.get("id", "")
            label = el.get("label", "")
            el_type = el.get("type", "")
            tgt = el.get("target", "")
            tgt_entry = pages.get(tgt, {}) if tgt else {}
            tgt_name = tgt_entry.get("name", tgt)
            tgt_role = tgt_entry.get("role", "")
            lines.append(
                f"    - id={el_id}  type={el_type}  "
                f"label=\"{label}\"  target={tgt} "
                f"(name=\"{tgt_name}\", role=\"{tgt_role}\")"
            )
            # Input branching metadata is also exposed so the verifier
            # can judge the fallback branch.
            if (el_type or "").lower() in ("input", "type", "text_input"):
                fb = el.get("fallback_target")
                match_kw = el.get("match")
                if fb:
                    fb_entry = pages.get(fb, {})
                    lines.append(
                        f"        · fallback_target={fb} "
                        f"(name=\"{fb_entry.get('name', fb)}\", "
                        f"role=\"{fb_entry.get('role', '')}\")"
                    )
                if match_kw:
                    lines.append(f"        · match=\"{match_kw}\"")
        lines.append("")
    return "\n".join(lines).rstrip()


def _format_tasks_block(cfg: AppConfig) -> str:
    """Render tasks as a compact text block for the verifier."""
    tasks = cfg.tasks
    if not tasks:
        return "(no tasks defined)"
    lines: list[str] = []
    for t in tasks:
        tid = t.get("id", "?")
        desc = t.get("description", "")
        path = t.get("path", [])
        lines.append(f"- {tid}: \"{desc}\"")
        lines.append(f"  path: {' → '.join(path)}")
    return "\n".join(lines)


def build_verifier_prompt(
    template_path: str | Path,
    cfg: AppConfig,
    category_name: str = "",
) -> str:
    raw = Path(template_path).read_text(encoding="utf-8")
    diff = cfg.raw.get("difficulty") or {}
    avg_e = diff.get("avg_elements_per_page", "(not set)")
    return Template(raw).safe_substitute(
        app_name=cfg.name,
        app_description=cfg.description,
        category_name=category_name or "(unspecified)",
        avg_elements_per_page=str(avg_e),
        graph_block=_format_graph_block(cfg),
        tasks_block=_format_tasks_block(cfg),
    )


# ── Response parsing ─────────────────────────────────────────────────

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_verifier_response(text: str) -> VerifierReport:
    """Extract the JSON object from the verifier's text response and
    coerce it into a VerifierReport. On parse failure we return an
    ``unknown`` verdict instead of silently passing — so downstream
    code can see the flake, log a warning, and optionally filter the
    level out of the curriculum. The raw_response + parse_error are
    preserved for debugging."""
    stripped = text.strip()
    # Strip ``` fences if any slipped through.
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped,
                          flags=re.IGNORECASE | re.MULTILINE)
    m = _JSON_BLOCK_RE.search(stripped)
    if not m:
        return VerifierReport(
            verdict="unknown",
            mismatches=[],
            raw_response=text,
            parse_error="no JSON object found in verifier response",
        )
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return VerifierReport(
            verdict="unknown",
            mismatches=[],
            raw_response=text,
            parse_error=f"JSON decode error: {e}",
        )

    verdict = str(data.get("verdict", "pass")).lower()
    raw_mismatches = data.get("mismatches") or []
    mismatches: list[Mismatch] = []
    for entry in raw_mismatches:
        if not isinstance(entry, dict):
            continue
        severity = str(entry.get("severity", "critical")).lower()
        if severity not in ("critical", "minor"):
            severity = "critical"
        mismatches.append(
            Mismatch(
                page_id=str(entry.get("page_id", "")),
                element_id=str(entry.get("element_id", "")),
                label=str(entry.get("label", "")),
                target_page=str(entry.get("target_page", "")),
                issue=str(entry.get("issue", "")),
                suggested_fix=str(entry.get("suggested_fix", "")),
                severity=severity,
            )
        )
    for ti in data.get("task_issues") or []:
        if isinstance(ti, dict) and ti.get("issue"):
            severity = str(ti.get("severity", "critical")).lower()
            if severity not in ("critical", "minor"):
                severity = "critical"
            mismatches.append(
                Mismatch(
                    page_id="",
                    element_id="",
                    label="",
                    target_page="",
                    issue=f"[task {ti.get('task_id', '?')}] {ti['issue']}",
                    suggested_fix="fix the task path or description",
                    severity=severity,
                )
            )
    for pi in data.get("page_issues") or []:
        if isinstance(pi, dict) and pi.get("issue"):
            severity = str(pi.get("severity", "critical")).lower()
            if severity not in ("critical", "minor"):
                severity = "critical"
            mismatches.append(
                Mismatch(
                    page_id=str(pi.get("page_id", "")),
                    element_id="",
                    label="",
                    target_page="",
                    issue=f"[page] {pi['issue']}",
                    suggested_fix="add more elements or fix page structure",
                    severity=severity,
                )
            )
    # Normalise: any mismatches → fail, even if the model said "pass".
    if mismatches and verdict != "fail":
        verdict = "fail"
    if not mismatches and verdict != "pass":
        verdict = "pass"
    return VerifierReport(verdict=verdict, mismatches=mismatches, raw_response=text)


# ── Pure-Python self-consistency checks (no LLM) ─────────────────────

_TOK_RE = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> set[str]:
    return {t for t in _TOK_RE.findall((s or "").lower()) if len(t) > 2}


def check_self_consistency(cfg: AppConfig) -> list[str]:
    """Cheap structural checks the planner often gets wrong but that
    don't need an LLM judge:

    1. Every ``press_back`` element targets a forward-graph ancestor of
       its host page (going back must rewind the navigation).
    2. Pages that declare a ``bottom_nav`` block all declare the SAME
       block (byte-identical after JSON normalisation) — the bottom
       nav is the global chrome, not a per-page artefact.
    3. Each page's ``name`` and ``role`` overlap by Jaccard >= 0.2 on
       content tokens (catches a page named "Settings" with
       role="cart_summary").

    All findings are surfaced as warnings only — the pipeline keeps
    rendering, but the strings are persisted in
    ``ui_structure._diagnostics`` so the UED teacher can downweight
    levels that produce many of them.
    """
    warnings: list[str] = []
    pages = cfg.pages

    # Forward graph: src_pid -> 1-hop targets
    fwd: dict[str, set[str]] = {}
    rev: dict[str, set[str]] = {}
    for src, pdata in pages.items():
        for el in pdata.get("elements", []) or []:
            tgt = el.get("target")
            if tgt and tgt in pages and tgt != src:
                fwd.setdefault(src, set()).add(tgt)
                rev.setdefault(tgt, set()).add(src)

    # ancestors[p] = pages from which p is forward-reachable in >=1 hops
    from collections import deque as _deque
    ancestors: dict[str, set[str]] = {}
    for pid in pages:
        seen: set[str] = set()
        queue = _deque(rev.get(pid, set()))
        while queue:
            p = queue.popleft()
            if p in seen:
                continue
            seen.add(p)
            for parent in rev.get(p, set()):
                if parent not in seen:
                    queue.append(parent)
        ancestors[pid] = seen

    # ── Check 1: press_back ─────────────────────────────────────────
    for pid, pdata in pages.items():
        for el in pdata.get("elements", []) or []:
            t = str(el.get("type") or "").lower()
            if t not in ("press_back", "back"):
                continue
            tgt = el.get("target")
            if not tgt or tgt not in pages:
                continue
            if tgt == pid:
                warnings.append(
                    f"page {pid} press_back targets itself"
                )
                continue
            if tgt not in ancestors.get(pid, set()):
                warnings.append(
                    f"page {pid} press_back -> {tgt}, but {tgt} is not a "
                    f"forward-graph ancestor of {pid}"
                )

    # ── Check 2: bottom_nav byte-identical ─────────────────────────
    nav_decls: list[tuple[str, str]] = []
    for pid, pdata in pages.items():
        nav = pdata.get("bottom_nav")
        if nav:
            nav_decls.append((pid, json.dumps(nav, sort_keys=True)))
    if len(nav_decls) > 1:
        first_pid, first_repr = nav_decls[0]
        for pid, repr_ in nav_decls[1:]:
            if repr_ != first_repr:
                warnings.append(
                    f"page {pid} bottom_nav diverges from {first_pid} "
                    f"(should be byte-identical across all pages — that's "
                    f"the shared-chrome contract)"
                )

    # ── Check 3: name <-> role token overlap ───────────────────────
    for pid, pdata in pages.items():
        name = str(pdata.get("name") or "")
        role = str(pdata.get("role") or "")
        if not name or not role:
            continue
        nt = _tokens(name)
        rt = _tokens(role)
        if not nt or not rt:
            continue
        inter = len(nt & rt)
        union = len(nt | rt)
        jaccard = inter / union if union else 0.0
        if jaccard < 0.2:
            warnings.append(
                f"page {pid} name={name!r} vs role={role!r} Jaccard="
                f"{jaccard:.2f} (<0.2) — name/role appear semantically unrelated"
            )

    return warnings


# ── Public API ───────────────────────────────────────────────────────

def verify_semantic_connectivity(
    cfg: AppConfig,
    prompt_template: str | Path,
    llm: LLMClient | None = None,
    model: str = "gpt-5.4-mini",
    category_name: str = "",
) -> VerifierReport:
    """Run one LLM judge pass over ``cfg`` and return a VerifierReport.

    Call site is expected to decide what to do with a failing verdict
    (re-prompt the planner, warn only, etc.).
    """
    client = llm or make_client(model)
    prompt = build_verifier_prompt(prompt_template, cfg, category_name)
    response = client.generate_html(prompt)
    return _parse_verifier_response(response)
