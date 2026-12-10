"""Stage A — skeleton-only planner.

Generates the page-graph skeleton (pages + edges + tasks, NO elements)
in a single LLM call and validates structural-only constraints:

    * task_count exact, max_task_path action-cost exact
    * every task hop backed by an edges: entry
    * no auth pages in task paths, no circular paths
    * all pages reachable from root_page via edges

Element-level rules (label honesty, density, input shapes) are NOT
checked here — they belong to Stage B (element fill).

Used by scripts/test_skeleton.py for milestone-1 empirical validation
of the two-stage approach. Once Stage A is reliable, Stage B will
consume the saved skeleton dict and fill `elements:`.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any

import yaml

from .difficulty import repair_difficulty_dict
from .llm_client import LLMClient


_FENCE_RE = re.compile(r"^```(?:yaml)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)

_AUTH_KEYWORDS = (
    "login", "log_in", "signin", "sign_in", "signup", "sign_up",
    "auth", "password", "reset_password", "forgot",
    "verify_email", "otp", "two_factor", "2fa",
)

# Always-injected fallback detail page. Stage B routes peer card-shaped
# elements here when the skeleton has no specific detail page for them
# — prevents the dead-UI failure mode where listed items ship as
# `type: display` because there is no skeleton target to point at.
# Exempted from reachability/orphan-drop checks: the page becomes
# reachable through element targets emitted at Stage B (which the
# loader turns into edges via the post-merge synthesis pass).
GENERIC_DETAIL_PID = "_item_detail_generic"
GENERIC_DETAIL_PAGE = {
    "name": "Selected Item Detail",
    "role": (
        "Fallback item detail view whose visible title, price, media, and "
        "metadata must be derived from the tapped incoming card label. Used "
        "only when Stage B routes listed item cards here because no "
        "item-specific detail page exists in the skeleton."
    ),
}


@dataclass
class SkeletonIssue:
    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


@dataclass
class SkeletonReport:
    issues: list[SkeletonIssue] = field(default_factory=list)
    page_count: int = 0
    edge_count: int = 0
    task_count: int = 0

    @property
    def passed(self) -> bool:
        return not self.issues


def _action_cost(action: str) -> int:
    action = str(action or "tap").strip().lower()
    if action in {"input", "type", "text_input"}:
        return 3
    if action in {"dropdown", "scroll_find"}:
        return 2
    return 1



_CONTROL_PRIMITIVES = {
    "tap",
    "type",
    "swipe",
    "long_press",
    "press_back",
    "press_home",
    "press_enter",
    "open_app",
}
_CONTROL_BEHAVIORS = {
    "navigate",
    "enter_text",
    "open_picker",
    "select_option",
    "toggle_state",
    "check_state",
    "scroll_reveal",
    "open_sidebar",
    "switch_tab",
    "open_sheet",
    "dismiss",
    "complete",
}


def _edge_control(edge: dict[str, Any]) -> dict[str, Any] | None:
    control = edge.get("control")
    return control if isinstance(control, dict) else None


def _strip_fences(text: str) -> str:
    if "```" not in text:
        return text
    return _FENCE_RE.sub("", text)


def _is_auth_page(pid: str) -> bool:
    pid_lower = (pid or "").lower()
    return any(kw in pid_lower for kw in _AUTH_KEYWORDS)


def _task_start_policy(skel: dict[str, Any]) -> str:
    app = skel.get("app") if isinstance(skel.get("app"), dict) else {}
    policy = str(
        app.get("task_start_policy")
        or skel.get("task_start_policy")
        or "reachable"
    ).strip().lower()
    return policy if policy in {"root", "reachable"} else "reachable"


def _edge_action_type(edge: dict[str, Any]) -> str:
    raw = str(edge.get("action") or "").strip().lower()
    if raw:
        return raw
    hint = str(edge.get("hint") or "").lower()
    if any(x in hint for x in ("dropdown", "select menu", "picker")):
        return "tap"
    if any(x in hint for x in ("scroll_find", "scroll find", "find by scrolling")):
        return "swipe"
    if any(x in hint for x in ("input", "type", "enter", "search", "query", "amount", "compose", "write")):
        return "input"
    if any(x in hint for x in ("toggle", "checkbox", "check ")):
        return "toggle"
    if "swipe" in hint:
        return "swipe"
    return "tap"


def _edge_action_cost(edge: dict[str, Any]) -> int:
    return _action_cost(_edge_action_type(edge))


_PAGE_ID_SAFE_RE = re.compile(r"[^a-z0-9_]+")

_DATE_TIME_SELECTION_RE = re.compile(
    r"\b("
    r"due date|start date|end date|deadline|calendar|schedule date|"
    r"appointment date|appointment time|delivery date|delivery time|"
    r"reminder time|\d{1,2}:\d{2}"
    r")\b",
    re.IGNORECASE,
)
_DATE_LIKE_VALUE_RE = re.compile(
    r"\b("
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?|"
    r"\d{1,2}/\d{1,2}(?:/\d{2,4})?|"
    r"\d{4}-\d{1,2}-\d{1,2}|"
    r"\d{1,2}:\d{2}"
    r")\b",
    re.IGNORECASE,
)
def _safe_page_id(*parts: Any) -> str:
    raw = "_".join(str(p or "") for p in parts)
    raw = _PAGE_ID_SAFE_RE.sub("_", raw.lower()).strip("_")
    raw = re.sub(r"_+", "_", raw)
    return raw[:80].strip("_") or "stage"


def _has_typed_value_intent(text: str) -> bool:
    low = re.sub(r"[_\-]+", " ", (text or "").lower())
    if re.search(
        r"\b(input|field|form|entry|editor|textarea|composer|textbox|text box)\b",
        low,
    ):
        return True
    if re.search(
        r"\b(input|field|form|placeholder|empty|editor|entry|textarea|composer)\b",
        low,
    ) and re.search(
        r"\b(entered|filled|typed|value|same form state|saved|set|updated|"
        r"populated|active|entry|label|tag|memo|note|description|name)\b",
        low,
    ):
        return True
    if re.search(r"\b(input|field|form|placeholder|empty)\b", low) and re.search(
        r"\b(entered|filled|typed|value|same form state|saved)\b",
        low,
    ):
        return True
    if re.search(r"\b(search|query)\b", low) and not re.search(
        r"\b(select|choose|open|view|detail|row|card|account|asset|payee|recipient)\b",
        low,
    ):
        return True
    if re.search(r"\b(compose|write|type|enter)\b", low) and re.search(
        r"\b(field|form|text|input)\b",
        low,
    ):
        return True
    return False


def _edge_typed_value(edge: dict[str, Any] | None) -> str:
    if not isinstance(edge, dict):
        return ""
    for key in ("match_content", "match", "value", "typed_value"):
        val = edge.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _is_date_typed_edge(edge: dict[str, Any] | None, context: str = "") -> bool:
    typed = _edge_typed_value(edge)
    if typed and _DATE_LIKE_VALUE_RE.search(typed):
        return True
    # If the planner has no concrete typed value yet, only reject when the
    # source/hint itself names a date/time field. Do not reject ordinary text
    # inputs merely because the next page is a date picker or review state.
    return bool(
        not typed
        and _DATE_TIME_SELECTION_RE.search(context or "")
        and re.search(r"\b(input|field|entry|text|type)\b", context or "", re.I)
    )


def _has_scroll_find_intent(text: str) -> bool:
    low = re.sub(r"[_\-]+", " ", (text or "").lower())
    return bool(
        re.search(r"\b(scroll|find|search|results?|list|rows?|saved|browse|directory|catalog|history)\b", low)
        and not re.search(r"\b(settings?|dashboard|overview|home|confirm|success|receipt)\b", low)
    )


def _same_screen_state_intent(src_page: Any, dst_page: Any) -> bool:
    if not isinstance(src_page, dict) or not isinstance(dst_page, dict):
        return False
    src_id = _safe_page_id(
        src_page.get("semantic_id")
        or src_page.get("id")
        or src_page.get("name")
    )
    dst_id = _safe_page_id(
        dst_page.get("semantic_id")
        or dst_page.get("id")
        or dst_page.get("name")
    )
    src_name = str(src_page.get("name") or "").strip().lower()
    dst_name = str(dst_page.get("name") or "").strip().lower()
    dst_role = str(dst_page.get("role") or "").strip().lower()
    if src_id and dst_id and (dst_id == src_id or dst_id.startswith(src_id + "_")):
        return True
    if src_name and src_name == dst_name:
        return True
    return (
        "same-screen" in dst_role
        or "same screen" in dst_role
        or "preserve the previous page title" in dst_role
    )


def _cost_recipe_examples(target_cost: int) -> str:
    if target_cost < 1:
        return ""
    def plan(items: list[str]) -> str:
        return "[" + ", ".join(items) + "]"

    def taps(n: int) -> list[str]:
        return ["tap"] * max(0, n)

    high_horizon = target_cost >= 16
    examples: list[str] = []

    if high_horizon:
        high_patterns: list[tuple[str, list[str], str]] = [
            (
                "TEMPLATE A locate a visible entity, edit values, review, and commit",
                ["tap", "tap", "tap", "input", "tap", "tap", "input", "tap"],
                "open section, open visible entity/detail, enter value, open picker, select option, enter another value, review/commit",
            ),
            (
                "TEMPLATE B create a new record with multiple form sections and proof",
                ["tap", "tap", "input", "tap", "tap", "input", "toggle", "tap", "checkbox", "tap"],
                "open create flow, open first section, enter value, open picker, select option, enter amount/name, toggle related setting, continue, accept/check, continue",
            ),
            (
                "TEMPLATE C compare visible candidates, choose one, configure options, then save",
                ["tap", "tap", "tap", "tap", "tap", "input", "tap", "checkbox", "tap"],
                "open candidates, open the named visible candidate, compare/detail, open options, choose option, enter value, review, check requirement, continue",
            ),
        ]
        for title, base_seq, meaning in high_patterns:
            base_cost = sum(_action_cost(a) for a in base_seq)
            if base_cost > target_cost:
                continue
            remaining = target_cost - base_cost
            # Extra taps are intentionally placed as explicit in-flow controls:
            # section/open-detail taps before data entry, and review/commit/proof
            # taps at the end. The blueprint prompt forbids proof-after-proof
            # tails, so these taps should be named as necessary user controls.
            prefix_taps = min(2, max(0, remaining - 2))
            suffix_taps = remaining - prefix_taps
            seq = base_seq[:2] + taps(prefix_taps) + base_seq[2:] + taps(suffix_taps)
            examples.append(
                f"{title}:\n"
                f"  edge_action_plan: {plan(seq)}\n"
                f"  workflow_stages length: {len(seq) + 1}\n"
                f"  cost_plan: \"ONE genuinely {target_cost}-action goal, every "
                f"hop a distinct necessary step: {meaning}"
                + (
                    f"; the goal is scoped large enough (more items / fields / "
                    f"options of the same workflow) that all {target_cost} "
                    "actions are real and unavoidable"
                    if (prefix_taps + suffix_taps) else ""
                )
                + f" = {target_cost}\"\n"
                "  Every hop is its OWN named workflow_stage and a REAL user "
                "action (open a specific item, enter a value, choose a required "
                "option, toggle/check a setting, review) — never a repeated bare "
                "tap. The extra length must come from a BIGGER goal (handle more "
                "items, fill more fields, configure more options), all placed "
                "BEFORE the terminal proof. The final action lands on the first "
                "terminal proof; do not add history/archive/dashboard steps "
                "after it."
            )
        return "\n".join(f"- {x}" for x in examples)

    def add_recipe(
        title: str,
        seq: list[str],
        cost_plan: str,
        *,
        high_only: bool = False,
        low_only: bool = False,
    ) -> None:
        if high_only and not high_horizon:
            return
        if low_only and high_horizon:
            return
        base_cost = sum(_action_cost(a) for a in seq)
        if base_cost > target_cost:
            return
        full_seq = seq + taps(target_cost - base_cost)
        tap_tail = target_cost - base_cost
        examples.append(
            f"{title}:\n"
            f"  edge_action_plan: {plan(full_seq)}\n"
            f"  workflow_stages length: {len(full_seq) + 1}\n"
            f"  cost_plan: \"{cost_plan}"
            + (
                f" + {tap_tail} real in-flow step tap(s) (each a DISTINCT "
                "open-detail / choose-option / review / confirm screen with its "
                "own workflow_stage — never a repeated bare nav tap)"
                if tap_tail else ""
            )
            + f" = {target_cost}\""
        )

    if target_cost >= 4 and not high_horizon:
        exact_recipes: dict[int, list[tuple[str, list[str], str]]] = {
            8: [
                (
                    "EXACT-8 create/edit one typed value plus picker/review/save",
                    ["tap", "input", "tap", "tap", "tap", "tap"],
                    "open form, enter the one user-named text value, open required picker/control, select visible value, review, save",
                ),
                (
                    "EXACT-8 existing item edit with one selected option",
                    ["tap", "tap", "tap", "tap", "tap", "tap", "tap", "tap"],
                    "open section, open concrete item, open edit control, open picker, select required option, review, save, view proof",
                ),
                (
                    "EXACT-8 locate existing item then update state",
                    ["tap", "swipe", "tap", "tap", "tap", "tap", "tap", "tap"],
                    "open long list, scroll to named item, open item, open picker, select required option, save, proof",
                ),
            ],
            10: [
                (
                    "EXACT-10 create/edit with typed value, picker, and binary state",
                    ["tap", "input", "tap", "tap", "toggle", "tap", "tap"],
                    "open form, enter one user-named value, open picker, select visible value, toggle required state, review, save",
                ),
                (
                    "EXACT-10 search/open/edit one typed value",
                    ["tap", "input", "tap", "input", "tap", "tap"],
                    "open search/form area, type query, open concrete result, type one user-named edit value, review, save",
                ),
            ],
        }
        for title, seq, meaning in exact_recipes.get(target_cost, []):
            examples.append(
                f"{title}:\n"
                f"  edge_action_plan: {plan(seq)}\n"
                f"  workflow_stages length: {len(seq) + 1}\n"
                f"  cost_plan: \"{meaning} = {target_cost}\"\n"
                "  No extra category/list/detail/review hops beyond these "
                "actions unless you replace another action and keep the same "
                "total."
            )
        seq = ["tap", "input"] + taps(target_cost - 4)
        examples.append(
            "TEMPLATE B navigate to a form/search field, then one input plus taps:\n"
            f"  edge_action_plan: {plan(seq)}\n"
            f"  workflow_stages length: {len(seq) + 1}\n"
            f"  cost_plan: \"1*tap + 1*input + {target_cost - 4}*tap = {target_cost}\""
        )
    if target_cost >= 7 and not high_horizon:
        seq = ["tap", "input", "tap", "tap", "tap"] + taps(target_cost - 7)
        examples.append(
            "TEMPLATE C navigate, input, then choose a required option:\n"
            f"  edge_action_plan: {plan(seq)}\n"
            f"  workflow_stages length: {len(seq) + 1}\n"
            f"  cost_plan: \"1*tap + 1*input + open picker tap + option tap + continue tap + {target_cost - 7}*tap = {target_cost}\""
        )
    if target_cost >= 7 and not high_horizon:
        seq = ["tap", "input", "input"] + taps(target_cost - 7)
        examples.append(
            "TEMPLATE D navigate to form, enter two required typed values, then review/commit:\n"
            f"  edge_action_plan: {plan(seq)}\n"
            f"  workflow_stages length: {len(seq) + 1}\n"
            f"  cost_plan: \"1*tap + 2*input + {target_cost - 7}*tap = {target_cost}\""
        )
    if target_cost >= 9:
        add_recipe(
            "TEMPLATE E multi-field create/edit workflow",
            ["tap", "input", "input", "tap", "tap", "tap"],
            "1*tap + 2*input + open picker tap + option tap + continue tap",
        )
    if target_cost >= 11:
        add_recipe(
            "TEMPLATE F locate existing item, configure values, then commit",
            ["tap", "swipe", "tap", "input", "input", "tap", "tap", "tap"],
            "1*tap + 1*swipe + row tap + 2*input + open picker tap + option tap + continue tap",
        )
    if target_cost >= 12:
        add_recipe(
            "TEMPLATE G form with option, toggle, and confirmation checkbox",
            ["tap", "input", "tap", "tap", "input", "toggle", "tap", "checkbox", "tap"],
            "1*tap + 2*input + open picker tap + option tap + 1*toggle + 1*checkbox + 3*continue tap",
        )
    if target_cost >= 11:
        add_recipe(
            "TEMPLATE I compare visible candidates, choose option, then enter value",
            ["tap", "tap", "tap", "tap", "tap", "input"],
            "5*tap + 1*input",
            high_only=True,
        )
        add_recipe(
            "TEMPLATE J browse feed, long-press context action, choose reason, then write note",
            ["tap", "swipe", "tap", "long_press", "tap", "tap", "input", "tap"],
            "5*tap + 1*swipe + 1*long_press + 1*input",
            high_only=True,
        )
        add_recipe(
            "TEMPLATE K settings workflow with search, selected option, toggle, checkbox, and typed label",
            ["tap", "swipe", "tap", "tap", "tap", "toggle", "tap", "checkbox", "tap", "input"],
            "7*tap + 1*swipe + 1*toggle + 1*checkbox + 1*input",
            high_only=True,
        )
    if target_cost >= 3 and not high_horizon:
        seq = ["tap", "swipe", "tap"] + taps(target_cost - 3)
        examples.append(
            "TEMPLATE H navigate to a long list, then locate workflow only:\n"
            f"  edge_action_plan: {plan(seq)}\n"
            f"  workflow_stages length: {len(seq) + 1}\n"
            f"  cost_plan: \"1*tap + 1*swipe + 1*row tap + {target_cost - 3}*tap = {target_cost}\"\n"
            "  Use only when a named existing item must be found in a long list/results screen; avoid for horizons >= 10 unless paired with later state-changing work."
        )
    return "\n".join(f"- {x}" for x in examples)


def build_task_blueprint_prompt(seed: dict[str, Any]) -> str:
    meta = seed.get("seed", seed)
    diff = repair_difficulty_dict(seed.get("difficulty"))
    target_cost = int(diff.get("max_task_path", 8))
    task_count = int(diff.get("task_count", 4))
    task_mode = seed.get("task_mode", "mix")
    selected = seed.get("tasks", []) or []
    selected_lines = []
    for t in selected:
        tid = t.get("id", "")
        name = t.get("name", "") or t.get("description", "")
        selected_lines.append(f"- id={tid}: {name}")
    selected_block = "\n".join(selected_lines) if selected_lines else "- none"
    return f"""You are designing only TASK BLUEPRINTS for a mobile GUI simulator.
Return one valid YAML document and nothing else.

Category: {meta.get("category_name", "") or "(unspecified)"}
App seed name: {(meta.get("name") or "(invent from category)").strip()}
Task mode: {task_mode}
Required task_count: {task_count}
Required action cost per task: exactly {target_cost}

Action costs:
tap/swipe/toggle/checkbox/long_press = 1
input = 3

Valid arithmetic patterns for this target:
{_cost_recipe_examples(target_cost)}

Pre-selected task intents:
{selected_block}

Design exactly {task_count} task blueprints. Each blueprint is a semantic
workflow contract; do not create pages or elements yet.

NON-NEGOTIABLES (check every task against these before output):
1. SIZE THE GOAL TO EXACTLY {target_cost} ACTIONS — a goal that honestly
   completes in fewer actions is the WRONG goal; replace it with a BIGGER
   one (a real create/configure/book/order workflow with several typed
   fields, several picker/toggle/checkbox options, review, and commit).
   Never keep a small goal and pad the plan — small-goal-plus-padding is
   the #1 failure.
2. THE INSTRUCTION IS THE WHOLE JOB. The user-facing `description` must
   explicitly ask for EVERY major outcome the workflow produces — written
   to the SAME size as the {target_cost}-action journey (name the values
   to enter, the options to set, the thing to confirm). A user who does
   exactly what the instruction says lands exactly on the terminal proof,
   no earlier.
3. ONE coherent journey toward ONE goal — never wander into a different
   module (audit, export, settings, history) that the instruction never
   asked for. Depth comes from MORE fields/options/review INSIDE the
   goal, not from visiting other features.
4. Use the REAL interaction mix the workflow implies, drawing on the FULL
   gesture vocabulary — typed inputs for values; dropdowns/pickers for
   choices (dropdowns are ENCOURAGED: open in place, pick an option);
   date/time pickers for dates; toggles/checkboxes for flags and consent;
   long_press for contextual row actions (rename / delete / manage);
   swipe for a row's swipe-action (archive / favorite) or a carousel;
   scroll_find when a long list genuinely must be searched. A plan that
   is all bare taps is wrong, and so is one that always uses the same
   two action kinds — vary the mix ACROSS the {task_count} tasks too.
   Vary the WORKFLOW SHAPE as well — not every task is a create-wizard.
   Across the {task_count} tasks, cover AT LEAST three different shapes:
     · create/configure wizard (form with fields + options + review)
     · search-then-edit (search an entity, open it, CHANGE something
       about it)
     · browse-detail-act (drill into a list item and act on it)
     · manage/maintain (rename / remove / reorder via a row's
       long_press or swipe action)
     · review/fix (find a flagged item and resolve it)
     · information lookup — the instruction is a QUESTION ("What was
       the total spent on X in March?"); the path navigates/filters to
       the screen that visibly shows the value and the agent ENDS by
       answering (the `answer` action) — no commit, the terminal proof
       IS the visible value
     · bulk manage (multi-select several rows via checkboxes, then ONE
       bulk action button — Archive Selected / Delete Selected)
   A typed value may commit EITHER via the keyboard (press_enter on a
   search field) or via the form's visible Next/Save/Search button —
   real apps use both; vary it.

Rules:
- DESIGN A TASK THAT GENUINELY NEEDS EXACTLY {target_cost} ACTIONS. The number
  {target_cost} is the EXACT action budget for this app. Your task's natural
  end-to-end workflow — from the start screen up to and INCLUDING the terminal
  proof — must require EXACTLY {target_cost} distinct, causally-necessary user
  actions. Not "a smaller task plus extra taps": the GOAL itself must be big
  enough that {target_cost} real steps are unavoidable.
- SIZE THE GOAL TO THE BUDGET (this is the #1 cause of failure). If a
  {target_cost}-action workflow does not fit your first idea, your GOAL IS TOO
  SMALL — replace it with a LARGER goal, do not pad. To make a goal genuinely
  longer, enlarge its SCOPE: handle MORE entities (add / compare / select 2-3
  items instead of 1), fill MORE fields (several distinct inputs), configure
  MORE options (multiple pickers, toggles, checkboxes), each carried across its
  own stage (gather → select → configure → enter values → review → commit →
  prove). Example: "share my arrival with a contact" is naturally ~12-14
  actions — at {target_cost}=16+ it is the WRONG, too-small goal; choose a
  bigger one like "plan a 3-stop trip with times and a route preference, then
  share it" that genuinely needs that many steps.
- COUNT BEFORE YOU OUTPUT. Add up the causally-necessary actions of your chosen
  workflow (input=3, dropdown/scroll_find=2, every other action=1). If the sum
  is below {target_cost}, the goal is too small — make it BIGGER (one more item
  to handle, one more field, one more required option), never add a bare
  navigation tap. If above, pick a tighter goal (one fewer item/field). Two
  consecutive taps with no new distinct purpose = filler and is FORBIDDEN.
- ALL the length lives BEFORE the terminal proof (richer gathering / selecting /
  configuring / reviewing). Never reach the proof early and then pad, and never
  add history / archive / dashboard / audit steps after the proof.
- Write AndroidWorld-style user instructions: imperative, concrete goals
  a phone user would receive, e.g. "Find the evening train to Midtown,
  and save the cheaper option to Saved Trips." Do not
  describe simulator internals, page ids, action counts, or verification
  mechanics in the user-facing `description`. Prefer outcome verbs such
  as Create, Send, Change, Find, Book, or Save over "Navigate to",
  "Open", or "Access" unless opening an app is the actual user goal.
- Add a private semantic contract for each task:
  `user_intent` explains why the user is doing it, `state_thread` names
  the entity/value that must carry across the workflow, and
  `visible_evidence` names what the terminal screen must visibly prove.
  These fields guide generation but are not shown to the user.
- Output a `state_ledger` for each task. It is the private contract that
  later generation stages must preserve:
    entity: primary entity the user is acting on;
    typed_values: concrete values entered by input actions;
    selected_values: dropdown/filter/date/list selections;
    binary_states: toggles/checkboxes/consent/flags that change state;
    review_evidence: values that must appear before commit;
    terminal_proof: values/status/result that must appear at the end.
  Every action in the plan must fill, refine, review, or commit one
  ledger item. If an action cannot be assigned to the ledger, it is
  padding and must be replaced.
- Each `edge_action_plan` must sum exactly to {target_cost}.
- Use the TEMPLATE examples only as arithmetic references. You may adapt
  the `edge_action_plan` when the app domain makes a different sequence more
  natural, as long as the action costs sum exactly to {target_cost} and every
  action is causally necessary.
- The number of actions in `edge_action_plan` is NOT required to be
  {target_cost}. It is shorter when it contains input.
- Do not round to {target_cost - 1} or {target_cost + 1}.
- Treat {target_cost} as COST UNITS, not as the number of screen hops.
  For every task, write the action list, compute the running total after
  each action, and stop exactly when the sum reaches {target_cost}. Then
  create exactly len(edge_action_plan)+1 workflow stages. If a natural
  workflow totals {target_cost + 1} or more, remove an optional field,
  optional category/list choice, extra review, or post-save detail step
  before writing the task. Do not expect Stage A to repair the arithmetic.
- Picker/date/menu selections consume TWO physical tap actions when closed:
  one tap opens the field/menu/calendar/sheet and one tap chooses the
  visible option/day/segment. If the picker is already open, selecting an
  option is one tap. Never budget a picker selection as a single abstract
  dropdown action.
- A create/edit flow with one typed text value and one date selection can
  fit {target_cost} by using a compact path such as open form -> input
  title/name -> open date control -> select visible day/apply -> review ->
  save. Do not also add an unrelated list/category/project picker unless
  the user goal names that value and the action total still equals
  {target_cost}.
- Use non-tap work only when the user's goal naturally requires it:
  free-form entry uses input, predefined choices use tap on option rows,
  chips, or date cells, offscreen discovery uses swipe to a same-list
  scrolled state then tap on the revealed row, binary preferences use
  toggle/checkbox, and press/gesture tasks may use long_press/swipe.
  Do not add type/toggle/checkbox/scroll merely to diversify.
- Tap-only or mostly-tap tasks are allowed when the real mobile job is
  selecting/opening/confirming visible controls. They must still have a
  concrete user outcome and must not be route tours.
- Long-horizon tasks must be multi-stage outcome workflows, not passive
  check/view/open/toggle-only tasks.
- If the target horizon is longer than a task's natural terminal proof,
  choose a richer task in the same category instead of padding. A valid
  long task should require multiple real ledger changes such as choosing
  an entity, entering a named value, selecting an option/date/method,
  changing a binary preference, reviewing the accumulated state, and
  committing it. Do not use short terminal goals whose proof is just
  "item opened", "sort applied", "filter visible", "item in cart",
  "promo visible", or "setting toggled" when the horizon is high.
- Every workflow stage must be causally necessary for the task outcome.
  No "extra browse", "misc settings", or generic detours just to spend
  actions. Later stages must visibly preserve or refine the state_thread.
- Treat the workflow as a finite ledger lifecycle:
  discover/open the entity, gather/edit required values, choose required
  options, review the accumulated ledger, commit it, then stop on the
  first screen that proves the outcome. There is no valid user-task stage
  after terminal proof unless the user-facing description explicitly asks
  to inspect that later destination.
- Do not append system/status destinations after a save/submit/confirm
  action. Background sync, audit trails, activity feeds, archive/history
  lists, dashboards, notification toasts, finalization queues, and logs are
  not task stages unless they are the named user goal.
- Every input action must correspond to exactly one concrete value that
  is part of the task outcome. If the task requires multiple values
  (name + amount, recipient + message, date + quantity), model them as
  separate sequential form states, each carrying prior values forward.
  Generic Continue, disclaimer, breadcrumb, step-counter, and summary
  rows are never input actions.
- Every concrete free-text value in `state_ledger.typed_values` must
  appear verbatim in the task `description`. If the user instruction does
  not name the value, the agent cannot know what to type. Do not invent
  hidden typed values that only exist inside the simulator.
- Do not write QA/tester instructions such as "confirm the", "verify it
  is correctly displayed", "check the task summary", or "ensure the final
  screen". Write the real mobile user goal only; the terminal evidence
  proves completion.
- Avoid adding "and confirm ..." or "then verify ..." clauses to the user
  instruction. If the outcome is saved, sent, posted, updated, assigned,
  or scheduled, the natural command ends there; proof belongs only in
  `visible_evidence` and `state_ledger.terminal_proof`.
- Due dates, deadlines, appointment dates, and calendar days are selected
  values, not free-text typed values, unless the user explicitly asks to
  type into a manual date field. Put such dates in selected_values or
  terminal_proof and model them with visible date/calendar controls.
- An input action is a typed-value interaction in the simulator:
  focus an empty/placeholder field, type the concrete value, then land on
  the same form/search context with that value visibly inserted. Never
  prefill the value on the source stage. If the workflow needs
  Submit/Save/Review/Apply after typing, model that as a separate later
  edge from the typed-value state; do not combine input and submit into
  one same-target hop.
- Do not put `input` as the first hop out of a generic dashboard/hub/list
  unless that source page is explicitly a search/form page. First navigate
  or scroll to the real form/search context, then use `input` on the field
  that receives a concrete value. Selecting an asset, payee, order type,
  list row, tab, card, or detail item is `tap`, never
  `input`.
- A submit/review/confirm tap must come after the required typed values
  have been entered and are visible in the carried state. Do not create a
  CTA that commits an empty amount, price, name, date, passenger count,
  or message field.
- For commit-style workflows, include a natural review/preview state
  before final confirmation. The review state shows all ledger values and
  has the final commit action; the terminal state proves the committed
  result. Do not let an early CTA silently complete the task.
- Use `swipe` only when the user is genuinely revealing a named item or
  panel that is offscreen in an overflowing list/carousel. Never use swipe
  as a substitute for Continue, Submit, Confirm, Review, or any bottom CTA.
- Do not use `swipe` on a list/directory that already
  visibly contains the target row/card. If the target is visible, tap that
  exact row/card directly. Use scrolling only when the target is plausibly
  below the fold or hidden by a genuinely full results list.
- Do not include `swipe` in a create/edit/submit/commit workflow
  unless the user-facing goal explicitly requires locating a named item
  in a long list before acting on it. Most form workflows should use
  taps, inputs, option-row taps, toggles, and review/commit taps instead.
- When a task must find an offscreen item in a list, results feed,
  directory, saved-items list, history, or app drawer, use `swipe` to a
  scrolled version of the same page, then a separate `tap` on the now
  visible item row/card.
- Never make a visible row/button whose label describes the agent gesture
  itself. The screen should be a real list/feed with normal entity rows;
  the task overlay may describe the gesture, but the app UI itself must
  contain app content and controls.
- List/directory selection must target one concrete entity row/card, not
  the whole list container. If the task is about one named record, the
  actionable element is that exact row/card only; other visible candidates
  are inert alternatives or target their own different detail pages, never
  the same task transition.
- Scroll continuity is part of the contract: a `swipe` action means the
  same list/results/directory screen is moved to reveal additional content,
  preserving app chrome, filters/query, typography, and row/card style. The
  following tap may open the found row. Do not model scroll as a jump to an
  unrelated page.
- Picker/filter/toggle/checkbox actions are in-place state changes:
  their destination stage is the same screen family with a selected,
  checked, or toggled value visible. The next workflow stage must remain on
  that applied-state screen and expose the selected value / on-off state /
  checked mark. If the user should proceed to review, detail, another field,
  or confirmation, add a later explicit `tap` action for a visible CTA such
  as Continue, Next, Apply, Review, Save, or Submit. Never let selecting a
  dropdown option, flipping a switch, or checking a box jump directly to the
  next editor/review page.
- Input/type actions happen on the CURRENT/source stage. Therefore the
  source stage name must be an active editable/search/form field such as
  "Amount Input", "Search Field", "Memo Field", or "Email Entry". Do not
  put `input` on a navigation edge whose source is a category, product,
  card, menu, list, or selector merely because the next stage is a field.
- Calendar/date selection is a compound mobile control, not a magic tap:
  open the date control, expose a visible month/calendar/list state,
  select a visible date or date range, confirm/apply if the workflow needs
  it, and show the selected date in review or terminal evidence.
- Calendar headers and navigation controls change or expose the calendar
  scope; they do not by themselves select a date value. If the desired
  scope is not visible, add a month/year picker, wheel, next/previous
  control or picker-opening step first. The value-selection step must operate
  on a visible day/range cell or an explicit Apply/Done control.
- Every visible actionable affordance must correspond to a plausible app
  transition: tabs switch sections, rows open their own details, toggles and
  checkboxes change in place, pickers reveal/select options, and CTAs
  advance only after required state is present. Do not create decorative
  clickable cards that all point to the task path.
- Never expose generator/verifier metadata as app UI: no visible "workflow
  stage", "state thread", "ledger", "terminal proof", "reference
  information", "workspace note", or "supporting detail" text.
- `workflow_stages` must have exactly len(edge_action_plan)+1 short stage names.
- No auth/login/password/OTP/2FA stages.
- Keep tasks diverse across app subareas and terminal outcomes.

Schema:
tasks:
  - id: <snake_case>
    description: |-
      <imperative concrete outcome>
    user_intent: |-
      <why this goal is useful to the user>
    state_thread: |-
      <entity/value carried through the workflow>
    visible_evidence: |-
      <terminal-screen proof of completion>
    state_ledger:
      entity: <primary entity>
      typed_values: [<value entered by input>, ...]
      selected_values: [<selected/filter/picker value>, ...]
      binary_states: [<toggle/checkbox state>, ...]
      review_evidence: [<value/status visible before commit>, ...]
      terminal_proof: [<value/status/result visible at terminal>, ...]
    edge_action_plan: [tap, input, tap, ...]
    workflow_stages: [root hub, ..., distinct completion/result]
    cost_plan: "<arithmetic ending in = {target_cost}>"

YAML safety:
- Use block scalars (`|-`) for description/user_intent/state_thread/
  visible_evidence. Do not wrap prose containing apostrophes in single
  quotes; invalid YAML wastes a generation attempt.
- In `state_ledger`, DOUBLE-QUOTE every scalar string and every list item.
  This is mandatory even for simple-looking values.
- Any value containing `:`, `#`, `[`, `]`, `{{`, `}}`, comma, apostrophe, or
  quote MUST be double-quoted and internal `"` characters must be escaped.
- BAD YAML:
    entity: Project: Website Redesign
    typed_values: [Budget: $4,500]
  GOOD YAML:
    entity: "Project: Website Redesign"
    typed_values: ["Budget: $4,500"]
- `edge_action_plan` is the only flow-style list that may contain unquoted
  bare action names. All other lists should contain double-quoted strings.

## FINAL SELF-CHECK — before emitting, verify EVERY task passes ALL of these.
(This is a BLUEPRINT — it has `edge_action_plan`, `workflow_stages` and
`state_ledger`; it has NO page `path` yet, that is built later.) These mirror
the validator; any miss is auto-rejected and forces a slow retry, so fix them
now rather than relying on the retry:
1. INPUT↔TYPED-VALUES COUNT: count the `input` actions in `edge_action_plan`.
   `state_ledger.typed_values` must hold EXACTLY that many concrete free-text
   values — no more, no fewer. A dropdown/option pick goes in `selected_values`,
   a toggle/checkbox in `binary_states`; neither is an `input` typed value.
2. VALUES IN DESCRIPTION: every value in `typed_values` appears VERBATIM in the
   task `description` (the agent can only type what the instruction names).
3. STAGE COUNT: `len(workflow_stages) == len(edge_action_plan) + 1` for every
   task (one stage per state, one action per transition between stages).
4. EXACT COST: a hop's cost is simply the number of primitive agent gestures it
   takes (the agent only ever taps, long-presses, swipes, or types). So:
   input (focus + type) = 3; dropdown / scroll_find (open-or-scroll + select
   tap) = 2; any single-gesture interaction (a plain tap, and likewise a
   toggle, checkbox, or long_press, which are each one tap/press) = 1.
   Recompute the running total hop-by-hop; it must equal the target EXACTLY and
   `cost_plan` must end in that number. Cost is just arithmetic — pick each
   hop's interaction to fit the REAL workflow, never to hit the number.
5. INPUT SEMANTICS: `input` means the agent types a concrete free-text value
   into a field. Do NOT label a non-typing interaction as `input`: choosing an
   asset/payee/order-type/row/card/detail/date/tab is a `tap` (a list shown via
   a dropdown/scrolled list is `dropdown`/`scroll_find`), and flipping a setting
   is `toggle`/`checkbox`. `edge_action_plan` must NOT start with `input` — the
   first action navigates to the form/search context.
6. NO AUTH stages (login/signup/password/OTP/2FA). NO tester/QA wording in the
   `description` ("confirm", "verify", "check", "ensure") — write the real goal.
Fix any failing task in place; emit only after all tasks pass every line above.
"""


def _extract_blueprint_tasks(doc: Any) -> list[dict[str, Any]]:
    if isinstance(doc, dict):
        raw = doc.get("tasks")
    else:
        raw = doc
    if not isinstance(raw, list):
        return []
    return [t for t in raw if isinstance(t, dict)]


def task_blueprint_issues(
    blueprints: list[dict[str, Any]],
    difficulty: dict[str, Any] | None,
) -> list[str]:
    diff = repair_difficulty_dict(difficulty)
    target_count = int(diff.get("task_count", 4))
    target_cost = int(diff.get("max_task_path", 8))
    issues: list[str] = []
    if len(blueprints) != target_count:
        issues.append(f"task_count {len(blueprints)} != target {target_count}")
    seen_ids: set[str] = set()
    seen_terminals: set[str] = set()
    action_profiles: list[tuple[str, ...]] = []
    tasks_with_non_tap = 0
    env_action_types: set[str] = set()
    meta_wording = (
        "confirm the", "verify that", "ensure that", "check that",
        "correctly displayed", "task summary", "final screen",
        "and confirm", "then confirm", "then verify", "verify the",
    )
    date_value_re = re.compile(
        r"\b("
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?|\d{1,2}/\d{1,2}|\d{4}-\d{1,2}-\d{1,2}"
        r")\b",
        re.IGNORECASE,
    )
    for i, task in enumerate(blueprints):
        tid = str(task.get("id") or f"task_{i}")
        if tid in seen_ids:
            issues.append(f"duplicate task id {tid}")
        seen_ids.add(tid)
        desc = str(task.get("description") or "")
        if not desc.strip():
            issues.append(f"{tid}: missing description")
        desc_l = desc.lower()
        for phrase in meta_wording:
            if phrase in desc_l:
                issues.append(
                    f"{tid}: description contains tester/meta wording "
                    f"{phrase!r}; write a user goal, not a QA instruction"
                )
                break
        for field in ("user_intent", "state_thread", "visible_evidence"):
            if not str(task.get(field) or "").strip():
                issues.append(f"{tid}: missing {field}")
        ledger = task.get("state_ledger")
        if not isinstance(ledger, dict):
            issues.append(f"{tid}: missing state_ledger")
            ledger = {}
        else:
            if not str(ledger.get("entity") or "").strip():
                issues.append(f"{tid}: state_ledger.entity missing")
            terminal_proof = ledger.get("terminal_proof")
            if not isinstance(terminal_proof, list) or not terminal_proof:
                issues.append(f"{tid}: state_ledger.terminal_proof missing")
        plan = task.get("edge_action_plan")
        actions: list[str] = []
        if isinstance(plan, list):
            actions = [str(a).strip().lower() for a in plan if str(a).strip()]
            if actions:
                action_profiles.append(tuple(actions))
                env_action_types.update(actions)
                if any(a not in {"tap", "press_back", "press_home", "press_enter"} for a in actions):
                    tasks_with_non_tap += 1
            abstract = [a for a in actions if a in {"dropdown", "scroll_find"}]
            if abstract:
                issues.append(
                    f"{tid}: edge_action_plan uses abstract action(s) "
                    f"{abstract}. Model real mobile physics instead: "
                    "tap open picker + tap option, or swipe to a scrolled "
                    "same-list state + tap row."
                )
            # The blueprint's declared plan IS the cost contract the skeleton
            # later realizes faithfully — so it must total EXACTLY target_cost
            # here, at the source. Without this check a 14-cost plan slips
            # through, the skeleton builds 14 correctly, and the skeleton loop
            # blames/retries the (already-correct) graph forever while the real
            # error stays frozen in the blueprint. Validating here moves the
            # cost convergence to the cheap blueprint retry (small YAML, no
            # pages/edges/render) instead of the expensive skeleton grind.
            plan_cost = sum(_action_cost(a) for a in actions)
            if actions and plan_cost != target_cost:
                direction = (
                    "Enlarge the goal (one more item / field / option, each a "
                    "real distinct step)" if plan_cost < target_cost
                    else "Tighten the goal (one fewer item / field / option)"
                )
                issues.append(
                    f"{tid}: edge_action_plan cost {plan_cost} != target "
                    f"{target_cost} (input=3, every other action=1). The whole "
                    f"task workflow must total EXACTLY {target_cost}. {direction} "
                    "— never pad or trim with bare navigation taps."
                )
        if not actions:
            issues.append(
                f"{tid}: missing or empty edge_action_plan (must declare an "
                f"action sequence totalling exactly {target_cost})"
            )
        typed_values_for_actions = ledger.get("typed_values") if isinstance(ledger, dict) else []
        selected_values = ledger.get("selected_values") if isinstance(ledger, dict) else []
        binary_states = ledger.get("binary_states") if isinstance(ledger, dict) else []
        if any(a in {"input", "type", "text_input"} for a in actions) and (
            not isinstance(typed_values_for_actions, list) or not typed_values_for_actions
        ):
            issues.append(
                f"{tid}: input action present but "
                "state_ledger.typed_values is empty"
            )
        if any(
            str(v or "").strip() for v in (selected_values if isinstance(selected_values, list) else [])
        ) and not any(a in {"tap", "toggle", "checkbox"} for a in actions):
            issues.append(
                f"{tid}: selected_values exist but the action plan has no "
                "physical tap/toggle/checkbox selection action"
            )
        if any(a in {"toggle", "checkbox"} for a in actions) and (
            not isinstance(binary_states, list) or not binary_states
        ):
            issues.append(
                f"{tid}: toggle/checkbox action present but "
                "state_ledger.binary_states is empty"
            )
        typed_values = ledger.get("typed_values") if isinstance(ledger, dict) else []
        # Do not judge input/editability from free-form stage names here.
        # Stage A blueprints are semantic contracts; Stage B must materialize
        # the real editable/search field for each input edge, and the element
        # audits validate that concrete UI. Inferring editability from labels
        # like "Product Detail" or "Delivery Note" creates false rejections and
        # prevents valid mobile workflows from reaching the element stage.
        if isinstance(typed_values, list):
            desc_norm = re.sub(r"\s+", " ", desc_l)
            date_context = any(
                tok in " ".join(
                    str(v).lower()
                    for v in (
                        [ledger.get("entity", "")]
                        + list(ledger.get("selected_values") or [])
                        + list(ledger.get("terminal_proof") or [])
                        + list(ledger.get("review_evidence") or [])
                    )
                )
                for tok in ("date", "due", "deadline", "calendar", "schedule")
            )
            for value in typed_values:
                value_s = str(value or "").strip()
                value_norm = re.sub(r"\s+", " ", value_s.lower())
                if value_norm and value_norm not in desc_norm:
                    issues.append(
                        f"{tid}: typed value {value_s!r} is not explicitly "
                        "present in the user instruction"
                    )
                if value_s and date_context and date_value_re.search(value_s):
                    issues.append(
                        f"{tid}: date-like value {value_s!r} appears in "
                        "typed_values; calendar/due-date values must be "
                        "selected via tap/dropdown/date-picker controls, "
                        "not typed as free text"
                    )
        stages = task.get("workflow_stages")
        if not isinstance(stages, list) or len(stages) < 2:
            issues.append(f"{tid}: workflow_stages missing or too short")
        else:
            terminal = str(stages[-1]).strip().lower()
            if terminal in seen_terminals:
                issues.append(f"{tid}: duplicate terminal workflow stage {terminal!r}")
            seen_terminals.add(terminal)
            # Do not judge input validity from free-form stage names here.
            # The structural contract is: an input action must have a typed
            # ledger value, and Stage B must materialize a real field for the
            # corresponding edge. Page/element audits catch that later with
            # actual graph context.
            bad_auth = [
                s for s in stages
                if any(kw in str(s).lower() for kw in _AUTH_KEYWORDS)
            ]
            if bad_auth:
                issues.append(f"{tid}: auth-like stages {bad_auth[:3]}")
    if len(action_profiles) > 1 and len(set(action_profiles)) == 1:
        issues.append(
            "all task blueprints share the same action profile; use varied "
            "interaction grammar across the batch"
        )
    if len(action_profiles) >= 3 and tasks_with_non_tap == 0:
        issues.append(
            "all task blueprints are tap-only; keep some tap-only tasks if "
            "realistic, but include at least one typed/scroll/state action "
            "elsewhere in the batch"
        )
    return issues


def _repair_blueprint_arithmetic(
    blueprints: list[dict[str, Any]],
    difficulty: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Deterministically fix small blueprint cost/stage bookkeeping drift.

    The LLM often lands one tap short/long while the task semantics are usable.
    This repair only edits `edge_action_plan`, `workflow_stages`, and
    `cost_plan`; semantic fields and user-facing task text stay untouched.
    """
    diff = repair_difficulty_dict(difficulty)
    target_cost = int(diff.get("max_task_path", 8))
    repaired = copy.deepcopy(blueprints)
    notes: list[str] = []
    date_value_re = re.compile(
        r"\b("
        r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?|\d{1,2}/\d{1,2}|\d{4}-\d{1,2}-\d{1,2}"
        r")\b",
        re.IGNORECASE,
    )

    def _entity_label(task: dict[str, Any]) -> str:
        ledger = task.get("state_ledger") if isinstance(task.get("state_ledger"), dict) else {}
        label = str(ledger.get("entity") or task.get("id") or "item").strip()
        label = re.sub(r"[_\-]+", " ", label)
        return label[:40] or "item"

    def _insert_stage_name(task: dict[str, Any], ordinal: int, terminal: Any) -> str:
        entity = _entity_label(task)
        terminal_s = str(terminal or "Result")
        names = (
            f"Review {entity} values",
            f"Confirm {entity} changes",
            f"Commit {entity} update",
            f"Show {entity} result",
        )
        name = names[ordinal % len(names)]
        if name.lower() == terminal_s.lower():
            name = f"Prepare {entity} proof"
        return name

    for task in repaired:
        if not isinstance(task, dict):
            continue
        tid = str(task.get("id") or "task")
        plan = task.get("edge_action_plan")
        if not isinstance(plan, list) or not plan:
            continue
        actions = [str(a or "tap").strip().lower() for a in plan]
        cost = sum(_action_cost(a) for a in actions)
        stages = task.get("workflow_stages")
        if not isinstance(stages, list) or not stages:
            stages = ["Root"] + [f"Step {i}" for i in range(1, len(actions))] + ["Result"]

        ledger = task.get("state_ledger") if isinstance(task.get("state_ledger"), dict) else {}
        if isinstance(ledger, dict):
            typed_values = ledger.get("typed_values")
            if isinstance(typed_values, list):
                moved_dates: list[str] = []
                kept_values: list[Any] = []
                for value in typed_values:
                    value_s = str(value or "").strip()
                    if value_s and date_value_re.search(value_s):
                        moved_dates.append(value_s)
                    else:
                        kept_values.append(value)
                if moved_dates:
                    selected_values = ledger.get("selected_values")
                    if not isinstance(selected_values, list):
                        selected_values = []
                    ledger["typed_values"] = kept_values
                    ledger["selected_values"] = list(selected_values) + moved_dates
                    for idx, action in enumerate(actions):
                        if action in {"input", "type", "text_input"}:
                            actions[idx] = "tap"
                            cost -= 2
                            notes.append(
                                f"{tid}: converted date input to visible date tap"
                            )
                            break

        # Prefer removing inert tap-like hops from the tail when over budget.
        while cost > target_cost and len(actions) > 1:
            excess = cost - target_cost
            remove_idx = None
            for idx in range(len(actions) - 1, -1, -1):
                action = actions[idx]
                if action in {"tap", "long_press", "swipe"} and _action_cost(action) <= excess:
                    remove_idx = idx
                    break
            if remove_idx is None:
                break
            removed = actions.pop(remove_idx)
            cost -= _action_cost(removed)
            if len(stages) > remove_idx + 1:
                stages.pop(remove_idx + 1)
            notes.append(f"{tid}: removed extra {removed} action to hit cost {target_cost}")

        # Add explicit pre-terminal taps when under budget. These represent
        # real review/continue/confirm controls before the first proof screen,
        # not screens after terminal proof.
        if cost < target_cost:
            insert_at = max(0, len(actions) - 1)
            missing = target_cost - cost
            for i in range(missing):
                actions.insert(insert_at + i, "tap")
                terminal = stages[-1] if stages else "Result"
                stage_name = _insert_stage_name(task, i, terminal)
                stages.insert(min(len(stages), insert_at + i + 1), stage_name)
            notes.append(f"{tid}: added {missing} pre-terminal tap action(s) to hit cost {target_cost}")

        # Align stage count exactly with the action plan.
        needed_stages = len(actions) + 1
        if len(stages) > needed_stages:
            terminal = stages[-1]
            stages = stages[: needed_stages - 1] + [terminal]
            notes.append(f"{tid}: truncated workflow_stages to {needed_stages}")
        while len(stages) < needed_stages:
            terminal = stages[-1] if stages else "Result"
            stage_name = _insert_stage_name(task, len(stages), terminal)
            stages.insert(max(0, len(stages) - 1), stage_name)
            notes.append(f"{tid}: padded workflow_stages to {needed_stages}")

        task["edge_action_plan"] = actions
        task["workflow_stages"] = stages
        task["cost_plan"] = f"deterministic repair: action cost = {target_cost}"
    return repaired, notes


def task_blueprint_semantic_issues(
    blueprints: list[dict[str, Any]],
    difficulty: dict[str, Any] | None,
    seed: dict[str, Any],
    llm: LLMClient,
) -> list[str]:
    """Rubric-based task realism audit.

    This deliberately avoids keyword lists and category-specific rules. The
    model judges whether each blueprint is a plausible benchmark episode,
    while code separately enforces arithmetic and schema invariants.
    """
    if not blueprints:
        return ["no blueprints to audit"]
    diff = repair_difficulty_dict(difficulty)
    meta = seed.get("seed", seed)
    prompt = (
        "You are auditing mobile GUI benchmark task blueprints before any "
        "page graph is generated. Return strict JSON only.\n\n"
        f"Category: {meta.get('category_name', '')}\n"
        f"App seed name: {meta.get('name') or '(invented)'}\n"
        f"Required task_count: {diff.get('task_count')}\n"
        f"Required exact action cost per task: {diff.get('max_task_path')}\n\n"
        "Audit rubric:\n"
        "- Do NOT audit arithmetic, action counts, edge_action_plan sums, or "
        "workflow_stages length. The later skeleton graph must make final "
        "paths, edge actions, and workflow stages consistent. Ignore "
        "cost_plan text even if it looks inconsistent.\n"
        "- PASS only if each blueprint is one realistic, useful phone-app job "
        "a user could naturally request in this category.\n"
        "- The description must be an outcome-level user instruction, not a "
        "route summary or a list of UI steps.\n"
        "- The state_thread must define one coherent ledger of entity/value/"
        "selection state that can persist across all workflow stages.\n"
        "- workflow_stages are allowed to be concrete mobile UI states such "
        "as list rows, editable fields, selector-open states, applied "
        "selector states, review pages, confirmation dialogs, processing "
        "states, and result/proof screens. Do not fail merely because the "
        "stage names are UI-specific; exact path benchmarking needs those "
        "source/destination states.\n"
        "- Every workflow stage must either gather required information, "
        "narrow a choice, change relevant state, review accumulated state, "
        "commit/apply the state, or prove completion. Reject only detached "
        "stages that do not carry the same task ledger.\n"
        "- A valid workflow stops at the first useful terminal proof. If the "
        "stage list keeps going after save/submit/confirm/proof into sync, "
        "history, archive, audit/log, activity feed, dashboard, notification, "
        "queue, finalized/final state, or generic records screens, fail it "
        "unless the user instruction explicitly asks to inspect that exact "
        "destination.\n"
        "- Do not fail solely because the final stage is named dashboard, "
        "details, receipt, ticket, or summary when it is the first screen "
        "showing the newly created/updated entity and concrete terminal "
        "evidence. Fail only if stages continue beyond that proof or the "
        "screen is generic and disconnected from the task ledger.\n"
        "- Do not call field-entry, selector-open, selected-value, review, "
        "apply, save, submit, confirmation, or first-result stages filler "
        "when they are before terminal proof and carry the task ledger. "
        "Those are valid distinct purposes for exact path-length tasks.\n"
        "- Do not accept a blueprint merely because every stage repeats the "
        "same entity name. Each stage must have a distinct ledger purpose: "
        "discover/open, gather/edit, select/change, review, commit/apply, "
        "processing, or prove. Stages that only restate completion are "
        "filler.\n"
        "- The visible_evidence must be a concrete terminal proof that the "
        "goal was completed or reached a useful review/result state.\n"
        "- Long-horizon tasks should be richer jobs, not short jobs padded "
        "with unrelated navigation. Judge semantic necessity, not keywords.\n\n"
        "Blueprints:\n"
        + yaml.safe_dump({"tasks": blueprints}, sort_keys=False, allow_unicode=True)
        + "\nOutput schema:\n"
        "{\n"
        "  \"verdict\": \"pass\" | \"fail\",\n"
        "  \"issues\": [\"task_id: concise issue\", ...]\n"
        "}\n"
    )
    try:
        raw = _strip_fences(llm.generate_html(prompt)).strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = yaml.safe_load(raw) or {}
    except Exception as e:
        return [f"semantic blueprint audit failed: {type(e).__name__}: {e}"]
    if not isinstance(parsed, dict):
        return ["semantic blueprint audit did not return an object"]
    verdict = str(parsed.get("verdict") or "").strip().lower()
    issues = [str(x).strip() for x in (parsed.get("issues") or []) if str(x).strip()]
    issues = [
        issue for issue in issues
        if not re.search(
            r"\b(cost|arithmetic|action count|sums?|total|workflow_stages length)\b",
            issue,
            re.IGNORECASE,
        )
    ]
    issues = [
        issue for issue in issues
        if not re.search(
            r"\b(list of UI steps|UI route|UI steps|granular UI|field entry|"
            r"field is a detached filler|workflow stages resemble.*field|"
            r"rather than logical workflow stages|source stage name)\b",
            issue,
            re.IGNORECASE,
        )
    ]
    if verdict == "pass" and not issues:
        return []
    # A failing semantic audit without an actionable issue cannot improve the
    # next generation attempt. Let the deterministic schema/ledger/difficulty
    # validators enforce hard constraints, and only retry semantic generation
    # when the audit supplies a concrete repair target.
    if not issues:
        return []
    return issues


def call_task_blueprints_once(
    llm: LLMClient,
    prompt: str,
    out_path: str | Path,
    model: str,
) -> list[dict[str, Any]]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[blueprint] calling {model} for task blueprints")
    text = _strip_fences(llm.generate_html(prompt)).strip()
    out_path.with_suffix(out_path.suffix + ".raw.txt").write_text(text, encoding="utf-8")
    parsed = yaml.safe_load(text)
    blueprints = _extract_blueprint_tasks(parsed)
    out_path.write_text(
        yaml.safe_dump({"tasks": blueprints}, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return blueprints


def task_blueprint_repair_loop(
    blueprints: list[dict[str, Any]],
    llm: LLMClient,
    base_prompt: str,
    out_path: str | Path,
    model: str,
    difficulty: dict[str, Any] | None,
    seed: dict[str, Any] | None = None,
    max_retries: int = 2,
) -> list[dict[str, Any]]:
    out_path = Path(out_path)
    seed = seed or {}
    issues = task_blueprint_issues(blueprints, difficulty)
    if not issues:
        issues = task_blueprint_semantic_issues(
            blueprints, difficulty, seed, llm,
        )
    for attempt in range(1, max_retries + 1):
        if not issues:
            break
        print(f"[blueprint] retry {attempt}/{max_retries} — {len(issues)} issue(s)")
        for issue in issues[:8]:
            print(f"  · {issue}")
        prev = yaml.safe_dump({"tasks": blueprints}, sort_keys=False, allow_unicode=True)
        # SURGICAL retry: regenerating ALL tasks just re-rolls the same 1-2
        # shortfall every time (each fresh task again lands near 14-15). Instead
        # name the exact per-task gap and FREEZE the already-correct tasks, so
        # the model only has to nudge the few off-cost plans onto the target.
        _tgt = int(repair_difficulty_dict(difficulty).get("max_task_path", 8))
        failing_ids = set()
        for issue in issues:
            m = re.match(r"\s*([A-Za-z0-9_]+):", str(issue))
            if m:
                failing_ids.add(m.group(1))
        fix_lines: list[str] = []
        for t in blueprints:
            if not isinstance(t, dict):
                continue
            tid = str(t.get("id") or "")
            if tid not in failing_ids:
                continue
            plan = [
                str(a).strip().lower()
                for a in (t.get("edge_action_plan") or [])
                if str(a).strip()
            ]
            c = sum(_action_cost(a) for a in plan)
            gap = _tgt - c
            if gap > 0:
                # The fix is a MINIMAL, precise list edit — append exactly `gap`
                # 1-cost actions — NOT a coarse semantic "enlarge the goal"
                # (adding an item/field swings cost by 2-3 and makes the model
                # overshoot/undershoot, oscillating 15->18->14 forever). One
                # extra review / confirm / continue / select-one-more-option
                # step is a legitimate small workflow step, not filler.
                how = (
                    f"SHORT by {gap}: append EXACTLY {gap} more 1-cost "
                    f"action(s) (tap) to this task's edge_action_plan — each a "
                    "real small step like 'review the summary', 'confirm', "
                    "'continue', or 'select one more option'. Keep every other "
                    "action in this plan IDENTICAL; do not restructure the "
                    f"task. New length lands exactly on {_tgt}."
                )
            elif gap < 0:
                how = (
                    f"OVER by {-gap}: remove EXACTLY {-gap} of the 1-cost (tap) "
                    "actions — drop the least essential review/continue hop(s). "
                    "Keep every other action IDENTICAL; do not restructure the "
                    f"task. New length lands exactly on {_tgt}."
                )
            else:
                how = ""
            if how:
                fix_lines.append(
                    f"  · {tid}: current edge_action_plan {plan} = {c}; "
                    f"target {_tgt}. {how}"
                )
        keep_ids = [
            str(t.get("id"))
            for t in blueprints
            if isinstance(t, dict) and str(t.get("id") or "") not in failing_ids
        ]
        other_issues = [
            f"  · {issue}" for issue in issues[:20]
            if not re.match(r"\s*[A-Za-z0-9_]+: edge_action_plan cost", str(issue))
        ]
        retry_prompt = "\n".join([
            base_prompt,
            "",
            "## RETRY — fix ONLY the off-cost tasks; keep the rest EXACTLY as-is.",
            (f"KEEP UNCHANGED (reproduce verbatim — same id, description, "
             f"state_ledger, workflow_stages, and edge_action_plan): {keep_ids}"
             if keep_ids else "All tasks need a cost fix."),
            "",
            "FIX THESE tasks so each edge_action_plan totals EXACTLY the target "
            f"({_tgt}; input=3, every other action=1). Make the SMALLEST possible "
            "edit to each listed plan — add or remove the exact number of 1-cost "
            "actions named below and change nothing else. Update each fixed "
            "task's workflow_stages to match its new plan length. Do NOT touch "
            "the kept tasks:",
            "",
            "IMPORTANT — this overrides the general 'never add a bare tap' / "
            "'enlarge the goal' guidance above FOR THIS COST FIX ONLY: a single "
            "real review / confirm / continue / one-more-option step IS allowed "
            "and expected to hit the exact count. That is a legitimate small "
            "workflow step, not the bulk padding the rule forbids. Do NOT "
            "reshape the goal or convert taps to inputs to change the cost.",
            *fix_lines,
            *(["", "Also resolve these other issues:", *other_issues]
              if other_issues else []),
            "",
            "Re-emit the complete YAML (all tasks; the kept ones identical, the "
            "listed ones fixed). Do not emit pages, edges, elements, or commentary.",
            "",
            "Previous blueprints:",
            "```yaml",
            prev,
            "```",
        ])
        try:
            # Retries SAMPLE (temp>0) instead of re-running the greedy decode:
            # at temperature 0 the LLM is deterministic, so re-prompting returns
            # the SAME failing blueprint (e.g. the same cost shortfall) no matter
            # how many times we ask. A hotter retry lets it escape that fixed
            # point and actually try a different design.
            _bp_temp = max(getattr(llm, "temperature", 0.0) or 0.0, 0.7)
            _prev_temp, llm.temperature = llm.temperature, _bp_temp
            try:
                blueprints = call_task_blueprints_once(llm, retry_prompt, out_path, model)
            finally:
                llm.temperature = _prev_temp
        except Exception as e:
            print(f"[blueprint] retry call failed: {type(e).__name__}: {e}")
            break
        issues = task_blueprint_issues(blueprints, difficulty)
        if not issues:
            issues = task_blueprint_semantic_issues(
                blueprints, difficulty, seed, llm,
            )
    if issues:
        raise ValueError("task blueprint validation failed: " + "; ".join(issues[:5]))
    return blueprints


def _format_blueprints_block(blueprints: list[dict[str, Any]]) -> str:
    if not blueprints:
        return "No task blueprints supplied."
    return yaml.safe_dump({"tasks": blueprints}, sort_keys=False, allow_unicode=True)


def _format_tasks_block(
    tasks: list[dict[str, Any]],
    task_count: int,
    task_path: int,
    mode: str,
    tasks_to_invent: int,
) -> str:
    """Same task-block contract as the full planner prompt — kept in
    sync deliberately so Stage A inherits the catalog reuse/invent/mix
    semantics already validated upstream.
    """
    reuse_n = len(tasks)
    strict_clause = (
        f"EVERY task path MUST have total action cost EXACTLY {task_path - 1}. "
        "Use edge action costs: tap/swipe/toggle/checkbox=1, input=3. "
        "Do not use abstract dropdown/scroll_find actions; model them as "
        "physical tap/swipe state transitions."
    )
    if mode == "invent" or reuse_n == 0:
        return (
            f"MODE: INVENT. Create EXACTLY {task_count} fresh, category-"
            f"specific tasks from scratch. {strict_clause} No two tasks "
            f"may share the same (penultimate, terminal) pair — the "
            f"(path[-2], path[-1]) tuple must be distinct across tasks."
        )
    if mode == "reuse":
        header = (
            f"MODE: REUSE. Emit EXACTLY {task_count} tasks using the "
            f"{reuse_n} pre-selected intents below VERBATIM (same id and "
            f"intent). Design a concrete `path` for each that lands on a "
            f"page completing the described action. {strict_clause}"
        )
        if tasks_to_invent > 0:
            header += (
                f" The library only has {reuse_n} intents, so invent "
                f"{tasks_to_invent} additional task(s) to reach "
                f"{task_count} total."
            )
    else:
        header = (
            f"MODE: MIX. Emit EXACTLY {task_count} tasks. Use the "
            f"{reuse_n} pre-selected intent(s) below as-is (keep their id "
            f"and name), then invent {tasks_to_invent} additional "
            f"task(s) unique to this app variant. {strict_clause}"
        )
    lines = [header, "", "Pre-selected task intents:"]
    for t in tasks:
        tid = t.get("id", "")
        name = t.get("name", "") or t.get("description", "")
        lines.append(f"  - id={tid}: {name}")
    return "\n".join(lines)


def _deep_path_block(task_path: int) -> str:
    target_cost = max(1, task_path - 1)
    if task_path < 6:
        return (
            f"- **EXACT-COST STRUCTURE**: every task path must total "
            f"EXACTLY {target_cost} actions. Use edge `action` values "
            f"rather than padding or shortening contrived flows."
        )
    return (
        "- **EXACT-COST STRUCTURE — extending short intents**: every task "
        f"path must total EXACTLY {target_cost} actions. A canonical intent "
        "(\"toggle setting\", \"search location\", \"find nearby place\") "
        f"often has only 3-6 natural progressive states. To reach {target_cost}, "
        "INSERT real intermediate pages — each with its own distinct `role` "
        "and on-graph affordances — drawn from these archetypes:\n"
        "    · DISCOVERY PREFIX:  hub → category → subcategory → list → "
        "filter → sorted_list  (adds 2-3 pages of narrowing)\n"
        "    · REFINEMENT MIDDLE: list → preview_card → detail → "
        "tabbed_section → expanded_section  (adds 2-3 pages of detail "
        "drill-down)\n"
        "    · FORM DEEPENING:    detail → form_step1 → form_step2 → "
        "review_summary → confirm_action → confirmation  (adds 2-4 pages "
        "of multi-step write)\n"
        "    · STATE-CHANGE TAIL: settings → category → item → "
        "confirm_dialog → flipped_state → state_visible_with_undo  (adds "
        "2-3 pages around a switch)\n"
        "    · ARTIFACT PUBLISH:  action → preview → publish → success → "
        "shareable_state  (adds 2-3 pages of post-action visibility)\n"
        "  Inserted pages MUST appear in `pages:` with a distinct `role:`, "
        "be wired in `edges:`, and contribute a NEW user-facing UI state "
        "(not a relabeled clone of an existing page).\n"
        "- **NEVER PAD BY REVISITING**: path-uniqueness is absolute. A "
        "single repeated page in the path is a hard FAIL — re-emit a "
        "fresh terminal sub-state instead.\n"
        "- **WHEN A CANONICAL INTENT IS TOO SHORT**: if a reused intent "
        "(e.g. \"Toggle a setting\", \"Open a conversation\") cannot reach "
        f"{target_cost} actions even with the archetypes above, REFRAME it to "
        "a richer adjacent action in the SAME category (e.g. \"reconfigure "
        "notification preferences across categories\" instead of a binary "
        "toggle) — keep the catalog `id` and add a more specific "
        "`description` reflecting the deeper flow."
    )


def build_skeleton_prompt(
    template_path: str | Path,
    seed: dict[str, Any],
) -> str:
    """Render the skeleton prompt template against a seed dict."""
    raw = Path(template_path).read_text(encoding="utf-8")
    meta = seed.get("seed", seed)
    diff = repair_difficulty_dict(seed.get("difficulty"))
    device = meta.get("device", {"width": 1080, "height": 2400})
    raw_name = (meta.get("name") or "").strip()
    raw_desc = (meta.get("description") or "").strip()
    app_name = raw_name or "(invent from category)"
    app_desc = raw_desc or "(invent from category)"
    fallback_id = (raw_name or meta.get("category_name") or "app").lower().replace(" ", "_")
    task_mode = seed.get("task_mode", "mix")
    task_count = int(diff.get("task_count", 4))
    task_path = int(diff.get("task_path") or int(diff.get("max_task_path", 8)) + 1)
    max_task_path = int(diff.get("max_task_path", max(1, task_path - 1)))
    tasks_to_invent = int(seed.get("tasks_to_invent", task_count))
    return Template(raw).safe_substitute(
        category_name=meta.get("category_name", "") or "(unspecified)",
        app_name=app_name,
        app_id=meta.get("app_id", fallback_id),
        app_description=app_desc,
        device_width=device.get("width", 1080),
        device_height=device.get("height", 2400),
        avg_elements_per_page=int(diff.get("avg_elements_per_page", 5)),
        deep_path_block=_deep_path_block(task_path),
        task_count=task_count,
        task_path=task_path,
        max_task_path=max_task_path,
        cost_recipes=_cost_recipe_examples(max_task_path),
        task_blueprints=_format_blueprints_block(seed.get("task_blueprints") or []),
        task_mode=task_mode,
        tasks_block=_format_tasks_block(
            seed.get("tasks", []),
            task_count,
            task_path,
            task_mode,
            tasks_to_invent,
        ),
    )


def _materialize_picker_options(skeleton: dict[str, Any]) -> list[str]:
    """Deterministically close open pickers (A1 — generation stability).

    The skeleton validator requires every option of an ``open_picker`` control
    to have its own tap edge from the opened page to a selected-state page. The
    LLM frequently wires only some options, which previously failed the run and
    forced 6 expensive LLM retries. Instead we COMPILE the declared contract:
    for each MISSING option we mint a same-screen selected-state page plus a
    `select_option` tap edge. This is not a heuristic guess — it materializes
    exactly the options the control already declares.
    """
    actions: list[str] = []
    pages = skeleton.get("pages")
    edges = skeleton.get("edges")
    if not isinstance(pages, dict) or not isinstance(edges, list):
        return actions

    outgoing: dict[str, list[dict[str, Any]]] = {}
    control_ids_by_src: dict[str, set[str]] = {}
    for e in edges:
        if not isinstance(e, dict):
            continue
        src = str(e.get("from") or "")
        outgoing.setdefault(src, []).append(e)
        oc = _edge_control(e)
        if isinstance(oc, dict) and oc.get("id"):
            control_ids_by_src.setdefault(src, set()).add(str(oc.get("id")))

    for e in list(edges):
        if not isinstance(e, dict):
            continue
        ctrl = _edge_control(e)
        if not isinstance(ctrl, dict):
            continue
        if str(ctrl.get("behavior") or "").strip().lower() != "open_picker":
            continue
        dst = str(e.get("to") or "")
        if dst not in pages or not isinstance(pages.get(dst), dict):
            continue
        options = [str(v).strip() for v in (ctrl.get("options") or []) if str(v).strip()]
        if len(options) < 2:
            continue
        wired: set[str] = set()
        for oe in outgoing.get(dst, []):
            if _edge_action_type(oe) != "tap":
                continue
            oc = _edge_control(oe)
            if isinstance(oc, dict):
                for key in ("label", "match"):
                    val = str(oc.get(key) or "").strip()
                    if val:
                        wired.add(val)
        missing = [opt for opt in options if opt not in wired]
        if not missing:
            continue
        dst_page = pages.get(dst) or {}
        # State-neutral title (D7 lesson): the selected-state page keeps the
        # picker screen's title; only the committed value changes.
        base_title = str(dst_page.get("name") or dst.replace("_", " ").title())
        used_cids = control_ids_by_src.setdefault(dst, set())
        for opt in missing:
            slug = re.sub(r"[^a-z0-9]+", "_", opt.lower()).strip("_") or "opt"
            new_pid = f"{dst}_{slug}"
            n = 2
            while new_pid in pages:
                new_pid = f"{dst}_{slug}_{n}"
                n += 1
            cid = f"opt_{slug}"
            n = 2
            while cid in used_cids:
                cid = f"opt_{slug}_{n}"
                n += 1
            used_cids.add(cid)
            pages[new_pid] = {
                "name": base_title,
                "role": (
                    f"Same-screen state after selecting '{opt}' in the picker on "
                    f"{base_title}. Keep the same screen, layout, and surrounding "
                    f"controls; show '{opt}' as the committed selected value and "
                    f"change only that value and its directly dependent text."
                ),
            }
            new_edge = {
                "from": dst,
                "to": new_pid,
                "action": "tap",
                "control": {
                    "id": cid,
                    "label": opt,
                    "match": opt,
                    "component": "list_row",
                    "primitive": "tap",
                    "behavior": "select_option",
                },
            }
            edges.append(new_edge)
            outgoing.setdefault(dst, []).append(new_edge)
            actions.append(
                f"picker-closure: materialized option '{opt}' on '{dst}' -> {new_pid}"
            )
    return actions


def _materialize_toggle_states(skeleton: dict[str, Any]) -> list[str]:
    """Deterministically close toggles/checkboxes (generation stability).

    A toggle / switch / checkbox is inherently a TWO-state control. The planner
    is asked only to DECLARE it with a single `toggle_state` / `check_state`
    edge from its base page A to its flipped-state page B; here we COMPILE the
    inherent return flip: if nothing already goes B -> A, we add the reverse
    toggle edge so the user can switch it ON and OFF. This is not a heuristic
    guess — it realises the two-state contract the declared control already
    implies, which is why the planner no longer hand-authors both directions
    (that inflated task-path action cost and caused page revisits). The reverse
    is added ONLY when B has no existing edge to A, so it never creates a
    duplicate hop.
    """
    actions: list[str] = []
    pages = skeleton.get("pages")
    edges = skeleton.get("edges")
    if not isinstance(pages, dict) or not isinstance(edges, list):
        return actions

    existing_pairs: set[tuple[str, str]] = set()
    control_ids_by_src: dict[str, set[str]] = {}
    for e in edges:
        if not isinstance(e, dict):
            continue
        existing_pairs.add((str(e.get("from") or ""), str(e.get("to") or "")))
        oc = _edge_control(e)
        if isinstance(oc, dict) and oc.get("id"):
            control_ids_by_src.setdefault(
                str(e.get("from") or ""), set()
            ).add(str(oc.get("id")))

    for e in list(edges):
        if not isinstance(e, dict):
            continue
        ctrl = _edge_control(e)
        if not isinstance(ctrl, dict):
            continue
        if str(ctrl.get("behavior") or "").strip().lower() not in {
            "toggle_state",
            "check_state",
        }:
            continue
        src = str(e.get("from") or "")
        dst = str(e.get("to") or "")
        if not src or not dst or src == dst:
            continue
        if src not in pages or dst not in pages:
            continue
        if (dst, src) in existing_pairs:
            continue  # already flips back (or B already reaches A) — leave it

        base_cid = str(ctrl.get("id") or "toggle")
        used = control_ids_by_src.setdefault(dst, set())
        cid = f"{base_cid}_back"
        n = 2
        while cid in used:
            cid = f"{base_cid}_back_{n}"
            n += 1
        used.add(cid)
        rev_edge = {
            "from": dst,
            "to": src,
            "action": str(e.get("action") or "toggle"),
            "control": {
                "id": cid,
                "label": ctrl.get("label") or "Toggle",
                "component": ctrl.get("component") or "switch",
                "primitive": ctrl.get("primitive") or "tap",
                "behavior": str(ctrl.get("behavior") or "toggle_state").strip().lower(),
            },
        }
        edges.append(rev_edge)
        existing_pairs.add((dst, src))
        actions.append(f"toggle-closure: flip-back '{dst}' -> {src}")
    return actions


def _materialize_app_structure(skeleton: dict[str, Any]) -> list[str]:
    """Realize the app's declared BREADTH (E1) deterministically.

    Gentle prompt instructions do not make the LLM build a complete app — it
    generates only the branches the tasks touch (a shopping app ends up with
    just Apparel -> Jackets). So the skeleton declares `app.app_structure`:
    a mapping of a primary hub page id to the real sibling sections/categories
    the complete product has (the LLM supplies the real names). Here we COMPILE
    that declaration: every declared section that the hub does not already reach
    becomes a real reachable landing page plus a tap edge from the hub. The HTML
    renderer fills each landing from its name/role, so the app gains honest
    browsable breadth (and honest distractor choices) without forcing the LLM
    to wire it all and without inventing generic names. Same pattern as
    `_materialize_picker_options`.
    """
    actions: list[str] = []
    app = skeleton.get("app") if isinstance(skeleton.get("app"), dict) else {}
    structure = app.get("app_structure")
    pages = skeleton.get("pages")
    edges = skeleton.get("edges")
    if not isinstance(structure, dict) or not isinstance(pages, dict) or not isinstance(edges, list):
        return actions

    out_targets: dict[str, set[str]] = {}
    control_ids: dict[str, set[str]] = {}
    for e in edges:
        if not isinstance(e, dict):
            continue
        s = str(e.get("from") or "")
        out_targets.setdefault(s, set()).add(str(e.get("to") or ""))
        oc = _edge_control(e)
        if isinstance(oc, dict) and oc.get("id"):
            control_ids.setdefault(s, set()).add(str(oc.get("id")))

    MAX_SECTIONS = 6  # keep breadth realistic and the app generatable
    for hub, sections in structure.items():
        if hub not in pages or not isinstance(pages.get(hub), dict):
            continue
        if not isinstance(sections, list):
            continue
        hub_name = str(pages[hub].get("name") or hub)
        existing = {
            str(pages[t].get("name", "")).strip().lower()
            for t in out_targets.get(hub, set()) if t in pages
        }
        used_cids = control_ids.setdefault(hub, set())
        made = 0
        for sec in sections:
            if made >= MAX_SECTIONS:
                break
            sec = str(sec).strip()
            if not sec or sec.lower() in existing:
                continue  # already a real branch of this hub
            slug = re.sub(r"[^a-z0-9]+", "_", sec.lower()).strip("_") or "section"
            new_pid = f"{hub}_{slug}"
            n = 2
            while new_pid in pages:
                new_pid = f"{hub}_{slug}_{n}"
                n += 1
            cid = f"open_{slug}"
            n = 2
            while cid in used_cids:
                cid = f"open_{slug}_{n}"
                n += 1
            used_cids.add(cid)
            pages[new_pid] = {
                "name": sec,
                "role": (
                    f"{sec} section of the app — a browsable listing the user can "
                    f"open from the {hub_name} hub. Show real {sec} content rows."
                ),
            }
            edges.append({
                "from": hub,
                "to": new_pid,
                "action": "tap",
                "control": {
                    "id": cid,
                    "label": sec,
                    "component": "list row",
                    "primitive": "tap",
                    "behavior": "navigate",
                },
            })
            existing.add(sec.lower())
            made += 1
            actions.append(
                f"app-structure: materialized section '{sec}' on hub '{hub}' -> {new_pid}"
            )
    return actions


def auto_repair_skeleton(
    skeleton: dict[str, Any],
    *,
    repair_task_paths: bool = False,
    target_cost: int | None = None,
) -> list[str]:
    """In-place mechanical fixes for skeleton issues the LLM tends to
    miss but that don't require redesign:

        * duplicate task rows with the same id are collapsed to one row.
        * **reachability orphans (not on any task path)**: drop the page
          and cascade-remove edges referencing it. Pages that ARE on a
          task path are kept; their unreachability is fixed transitively
          by the generated graph.

    Returns a list of human-readable action strings for logging. The
    caller is responsible for re-writing the skeleton to disk if any
    actions were applied.
    """
    actions: list[str] = []
    if not isinstance(skeleton, dict):
        return actions
    pages = skeleton.get("pages")
    edges = skeleton.get("edges")
    tasks = skeleton.get("tasks")
    app = skeleton.get("app") or {}
    if not isinstance(pages, dict) or not isinstance(edges, list):
        return actions

    # A1: close open pickers deterministically BEFORE indexing, so the minted
    # option pages/edges are included in reachability and not dropped.
    actions += _materialize_picker_options(skeleton)
    # Same deterministic-compile pattern for toggles/checkboxes: realise the
    # declared two-state control's return flip (no LLM hand-authoring of both
    # directions, which inflated task-path cost and caused revisits).
    actions += _materialize_toggle_states(skeleton)
    # E1: realize the declared app breadth (sibling sections/categories) so the
    # app is a complete browsable product, not just the task paths. Runs before
    # indexing so the new section pages/edges count as reachable.
    actions += _materialize_app_structure(skeleton)

    page_ids: set[str] = set(pages.keys())
    adjacency: dict[str, set[str]] = {pid: set() for pid in page_ids}
    edge_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for e in edges:
        if not isinstance(e, dict):
            continue
        src = e.get("from")
        dst = e.get("to")
        if src in page_ids and dst in page_ids and src != dst:
            adjacency[src].add(dst)
            edge_by_pair[(src, dst)] = e

    def _drop_unreachable_non_task_pages() -> None:
        root = app.get("root_page") if isinstance(app, dict) else None
        if not root or root not in page_ids:
            return
        reachable: set[str] = {root}
        frontier = [root]
        while frontier:
            cur = frontier.pop()
            for nxt in adjacency.get(cur, ()):
                if nxt not in reachable:
                    reachable.add(nxt)
                    frontier.append(nxt)
        task_pages: set[str] = set()
        if isinstance(tasks, list):
            for t in tasks:
                if isinstance(t, dict) and isinstance(t.get("path"), list):
                    task_pages.update(
                        p for p in t["path"] if isinstance(p, str)
                    )
        droppable = (set(pages.keys()) - reachable) - task_pages - {GENERIC_DETAIL_PID}
        if not droppable:
            return
        for pid in droppable:
            pages.pop(pid, None)
            page_ids.discard(pid)
            actions.append(f"dropped orphan page {pid}")
        edges[:] = [
            e for e in edges
            if isinstance(e, dict)
            and e.get("from") not in droppable
            and e.get("to") not in droppable
        ]

    def _normalize_state_edge_pages() -> None:
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            action = str(edge.get("action") or "").strip().lower()
            if action not in {"dropdown", "toggle", "checkbox"}:
                continue
            src = edge.get("from")
            dst = edge.get("to")
            if not isinstance(src, str) or not isinstance(dst, str):
                continue
            src_page = pages.get(src)
            dst_page = pages.get(dst)
            if not isinstance(src_page, dict) or not isinstance(dst_page, dict):
                continue
            if _same_screen_state_intent(src_page, dst_page):
                continue
            src_name = str(src_page.get("name") or "").strip()
            dst_name = str(dst_page.get("name") or dst.replace("_", " ")).strip()
            dst_page["name"] = src_name or dst_name
            dst_page["role"] = (
                f"Same-screen state after {action} - {dst_name}. Preserve the "
                "previous page title, layout family, entity, and surrounding "
                "controls; only the selected/checked/toggled value and "
                "directly related enabled content may change. "
                f"Prior role: {dst_page.get('role') or dst_name}."
            )
            edge["hint"] = (
                f"{action} updates this same screen state to show {dst_name}; "
                "do not navigate to a new detail/profile/review page"
            )
            actions.append(
                f"normalized {action} edge {src} → {dst} as same-screen state"
            )

    if isinstance(tasks, list):
        # Dedupe task entries that share an id. The LLM occasionally
        # emits a fixed-up second copy of a task during its own internal
        # repair without removing the broken first copy (#218 A3 pattern:
        # `set_custom_user_status` appears twice — circular original
        # followed by clean retry). Keep the variant whose path is
        # non-circular; among non-circular candidates keep the longest
        # path (matches the target_path constraint better); fall back
        # to the LAST occurrence to honor the LLM's own correction.
        seen_index: dict[str, int] = {}
        for idx, t in enumerate(tasks):
            if not isinstance(t, dict):
                continue
            tid = t.get("id")
            if not isinstance(tid, str) or not tid:
                continue
            prev = seen_index.get(tid)
            if prev is None:
                seen_index[tid] = idx
                continue
            t_prev = tasks[prev]
            def _circular(task: Any) -> bool:
                p = task.get("path") if isinstance(task, dict) else None
                return (isinstance(p, list)
                        and len(p) != len({x for x in p if isinstance(x, str)}))
            cur_circ, prev_circ = _circular(t), _circular(t_prev)
            if cur_circ and not prev_circ:
                winner = prev
            elif prev_circ and not cur_circ:
                winner = idx
            else:
                cur_len = len(t.get("path") or []) if isinstance(t, dict) else 0
                prev_len = len(t_prev.get("path") or []) if isinstance(t_prev, dict) else 0
                winner = idx if cur_len >= prev_len else prev
            seen_index[tid] = winner
        keep = set(seen_index.values())
        if len(keep) != sum(1 for t in tasks if isinstance(t, dict) and t.get("id")):
            new_tasks: list[Any] = []
            dropped: list[str] = []
            for idx, t in enumerate(tasks):
                if not isinstance(t, dict) or not t.get("id"):
                    new_tasks.append(t)
                    continue
                if idx in keep:
                    new_tasks.append(t)
                else:
                    dropped.append(str(t.get("id")))
            tasks[:] = new_tasks
            if dropped:
                actions.append(
                    f"deduped task entries (kept later/non-circular variants, "
                    f"dropped {len(dropped)} duplicate(s): {dropped})"
                )

        if target_cost is not None:
            actions.extend(
                _reroute_tasks_to_existing_exact_paths(
                    skeleton,
                    target_cost,
                )
            )

        if not repair_task_paths:
            _normalize_state_edge_pages()
            _drop_unreachable_non_task_pages()
            return actions

        for t in tasks:
            if not isinstance(t, dict):
                continue
            path = t.get("path")
            if not isinstance(path, list):
                continue
            plan = t.get("edge_action_plan")
            norm_plan: list[str] = []
            if isinstance(plan, list):
                norm_plan = [
                    str(a).strip().lower()
                    for a in plan
                    if isinstance(a, str) and str(a).strip()
                ]
            stages = t.get("workflow_stages")
            has_stage_contract = (
                norm_plan
                and isinstance(stages, list)
                and len(stages) == len(norm_plan) + 1
            )
            path_has_issue = (
                bool(norm_plan)
                and (
                    len(path) != len(norm_plan) + 1
                    or len(path) != len({p for p in path if isinstance(p, str)})
                    or any(p not in page_ids for p in path if isinstance(p, str))
                )
            )
            force_stage_pages = False
            if has_stage_contract and not path_has_issue:
                for i, planned_action in enumerate(norm_plan):
                    if planned_action not in {
                        "input", "type", "text_input",
                        "scroll_find", "dropdown", "toggle", "checkbox",
                    }:
                        continue
                    if i + 1 >= len(path):
                        continue
                    src, dst = path[i], path[i + 1]
                    src_page = pages.get(src) if isinstance(src, str) else {}
                    dst_page = pages.get(dst) if isinstance(dst, str) else {}
                    edge = edge_by_pair.get((src, dst))
                    existing_action = (
                        _edge_action_type(edge)
                        if isinstance(edge, dict)
                        else ""
                    )
                    if (
                        existing_action
                        and existing_action != planned_action
                        and planned_action in {
                            "input", "type", "text_input",
                            "scroll_find", "dropdown", "toggle", "checkbox",
                        }
                    ):
                        path_has_issue = True
                        force_stage_pages = True
                        actions.append(
                            f"rematerializing task '{t.get('id') or 'task'}' "
                            "path because an existing edge action would need "
                            f"unsafe semantic sync ({existing_action} -> "
                            f"{planned_action})"
                        )
                        break
                    edge_text = " ".join([
                        str(src),
                        str(dst),
                        str((src_page or {}).get("name") or ""),
                        str((src_page or {}).get("role") or ""),
                        str((dst_page or {}).get("name") or ""),
                        str((dst_page or {}).get("role") or ""),
                    ])
                    date_edge_text = " ".join([
                        str((src_page or {}).get("name") or ""),
                    ])
                    if (
                        planned_action in {"input", "type", "text_input"}
                        and (
                            not (
                                _edge_typed_value(edge)
                                or _has_typed_value_intent(edge_text)
                            )
                            or _is_date_typed_edge(edge, date_edge_text)
                        )
                    ):
                        path_has_issue = True
                        force_stage_pages = True
                        actions.append(
                            f"rematerializing task '{t.get('id') or 'task'}' "
                            "path because an input hop drifted onto "
                            "non-field navigation"
                        )
                        break
                    if (
                        planned_action in {"dropdown", "toggle", "checkbox"}
                        and not _same_screen_state_intent(src_page, dst_page)
                    ):
                        path_has_issue = True
                        force_stage_pages = True
                        actions.append(
                            f"rematerializing task '{t.get('id') or 'task'}' "
                            f"path because a {planned_action} hop drifted "
                            "onto navigation instead of an in-place state"
                        )
                        break
                    if (
                        planned_action == "scroll_find"
                        and not _has_scroll_find_intent(edge_text)
                    ):
                        path_has_issue = True
                        force_stage_pages = True
                        actions.append(
                            f"rematerializing task '{t.get('id') or 'task'}' "
                            "path because a scroll_find hop drifted onto "
                            "non-list navigation"
                        )
                        break
            if has_stage_contract and path_has_issue:
                tid = str(t.get("id") or "task")
                new_path: list[str] = []
                used: set[str] = set()
                root = app.get("root_page") if isinstance(app, dict) else None
                start_page = (
                    root
                    if isinstance(root, str) and root in page_ids
                    else (
                        path[0]
                        if path
                        and isinstance(path[0], str)
                        and path[0] in page_ids
                        else root
                    )
                )
                for idx, stage in enumerate(stages):
                    if (
                        idx == 0
                        and isinstance(start_page, str)
                        and start_page in page_ids
                    ):
                        pid = start_page
                    else:
                        base = _safe_page_id(tid, idx, stage)
                        if base in pages and base not in used:
                            pid = base
                        else:
                            pid = base
                            suffix = 2
                            while pid in pages or pid in used:
                                pid = f"{base}_{suffix}"
                                suffix += 1
                            stage_text = str(stage or f"Stage {idx + 1}")
                            incoming_action = (
                                norm_plan[idx - 1]
                                if 0 < idx <= len(norm_plan)
                                else ""
                            )
                            prev_page = (
                                pages.get(new_path[-1])
                                if new_path and isinstance(new_path[-1], str)
                                else None
                            )
                            prev_name = (
                                prev_page.get("name")
                                if isinstance(prev_page, dict)
                                else None
                            )
                            state_action = incoming_action in {
                                "dropdown", "toggle", "checkbox",
                            }
                            page_name = (
                                str(prev_name or stage_text)[:64]
                                if state_action
                                else stage_text[:64]
                            )
                            if state_action:
                                role = (
                                    f"{page_name} with the selected setting applied. "
                                    "Keep the same screen family and surrounding "
                                    "controls visible; show only the changed value "
                                    "and any enabled next action."
                                )
                            else:
                                role = (
                                    f"{stage_text}. Show app-native content and "
                                    "controls for this screen; do not expose task "
                                    "planning notes or verifier evidence as UI text."
                                )
                            pages[pid] = {
                                "name": page_name,
                                "role": role,
                            }
                            page_ids.add(pid)
                            adjacency.setdefault(pid, set())
                    new_path.append(pid)
                    used.add(pid)
                t["path"] = new_path
                path = new_path
                actions.append(
                    f"materialized task '{tid}' path from blueprint "
                    f"workflow_stages ({len(norm_plan)} actions)"
                )
            for i in range(len(path) - 1):
                src, dst = path[i], path[i + 1]
                if not (isinstance(src, str) and isinstance(dst, str)):
                    continue
                planned_action = (
                    norm_plan[i] if i < len(norm_plan) else "tap"
                )
                if (src in page_ids and dst in page_ids and src != dst
                        and dst not in adjacency[src]):
                    dst_page = pages.get(dst)
                    dst_name = (
                        dst_page.get("name") if isinstance(dst_page, dict) else None
                    ) or dst.replace("_", " ")
                    if planned_action in {"input", "type", "text_input"}:
                        hint = (
                            f"type the task value into the active field to show "
                            f"{dst_name}; this must be a real editable input "
                            "field, not a button or list row"
                        )
                    elif planned_action in {"dropdown", "toggle", "checkbox"}:
                        hint = (
                            f"{planned_action} updates this same screen state "
                            f"to show {dst_name}; do not navigate to a new "
                            "detail/profile/review page"
                        )
                    elif planned_action == "scroll_find":
                        hint = (
                            f"scroll list to reveal and choose {dst_name}; "
                            "the scroll reveals the row before the row tap opens "
                            "the target"
                        )
                    else:
                        hint = f"navigate to {dst_name}"
                    edges.append({
                        "from": src,
                        "to": dst,
                        "action": planned_action,
                        "hint": hint,
                    })
                    adjacency[src].add(dst)
                    edge_by_pair[(src, dst)] = edges[-1]
                    actions.append(f"added edge {src} → {dst}")
                elif (src, dst) in edge_by_pair and i < len(norm_plan):
                    edge = edge_by_pair[(src, dst)]
                    old_action = str(edge.get("action") or "tap").strip().lower()
                    if old_action != planned_action:
                        edge["action"] = planned_action
                        actions.append(
                            f"synced edge action {src} → {dst}: "
                            f"{old_action} -> {planned_action}"
                        )

        for edge in list(edges):
            if not isinstance(edge, dict):
                continue
            action = str(edge.get("action") or "").strip().lower()
            if action not in {"dropdown", "toggle", "checkbox"}:
                continue
            src = edge.get("from")
            dst = edge.get("to")
            if not isinstance(src, str) or not isinstance(dst, str):
                continue
            src_page = pages.get(src)
            dst_page = pages.get(dst)
            if not isinstance(src_page, dict) or not isinstance(dst_page, dict):
                continue
            if _same_screen_state_intent(src_page, dst_page):
                continue
            src_name = str(src_page.get("name") or "").strip()
            dst_name = str(dst_page.get("name") or dst.replace("_", " ")).strip()
            dst_page["name"] = src_name or dst_name
            dst_page["role"] = (
                f"Same-screen state after {action} - {dst_name}. Preserve the "
                "previous page title, layout family, entity, and surrounding "
                "controls; only the selected/checked/toggled value and "
                "directly related enabled content may change. "
                f"Prior role: {dst_page.get('role') or dst_name}."
            )
            edge["hint"] = (
                f"{action} updates this same screen state to show {dst_name}; "
                "do not navigate to a new detail/profile/review page"
            )
            actions.append(
                f"normalized {action} edge {src} → {dst} as same-screen state"
            )

        # Self-loop edges are never meaningful mobile transitions: one user
        # action must move to a distinct rendered state. They often come from
        # the LLM trying to express "same screen with updated state" without
        # allocating the updated state page. Task paths are materialized above
        # with distinct per-stage pages, so non-task self-loops can be safely
        # removed before reachability/validator checks.
        task_edge_pairs = {
            (p[i], p[i + 1])
            for t in tasks if isinstance(t, dict)
            for p in [t.get("path") or []] if isinstance(p, list)
            for i in range(len(p) - 1)
            if isinstance(p[i], str) and isinstance(p[i + 1], str)
        }
        kept_edges: list[dict[str, Any]] = []
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            src = edge.get("from")
            dst = edge.get("to")
            if src == dst and (src, dst) not in task_edge_pairs:
                if isinstance(src, str):
                    adjacency.get(src, set()).discard(src)
                actions.append(f"dropped non-task self-loop edge on {src}")
                continue
            kept_edges.append(edge)
        if len(kept_edges) != len(edges):
            skeleton["edges"] = kept_edges
            edges = kept_edges

    _drop_unreachable_non_task_pages()
    return actions


def _reroute_tasks_to_existing_exact_paths(
    skeleton: dict[str, Any],
    target_cost: int,
) -> list[str]:
    """Use only existing pages/edges to align task paths to exact cost.

    This does not synthesize pages, controls, or edges. It only replaces a
    task path with another route already present in the LLM-designed graph,
    and only when that route reaches the same terminal page.
    """
    actions: list[str] = []
    if target_cost <= 0:
        return actions
    pages = skeleton.get("pages")
    edges = skeleton.get("edges")
    tasks = skeleton.get("tasks")
    app = skeleton.get("app") or {}
    if not isinstance(pages, dict) or not isinstance(edges, list) or not isinstance(tasks, list):
        return actions
    root = str(app.get("root_page") or "").strip()
    if not root or root not in pages:
        return actions

    adjacency: dict[str, list[tuple[str, str]]] = {pid: [] for pid in pages}
    edge_actions: dict[tuple[str, str], str] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = str(edge.get("from") or "").strip()
        dst = str(edge.get("to") or "").strip()
        if not src or not dst or src == dst or src not in pages or dst not in pages:
            continue
        action = _edge_action_type(edge)
        adjacency.setdefault(src, []).append((dst, action))
        edge_actions[(src, dst)] = action

    def path_actions(path: list[str]) -> list[str] | None:
        out: list[str] = []
        for src, dst in zip(path, path[1:]):
            action = edge_actions.get((src, dst))
            if not action:
                return None
            out.append(action)
        return out

    def path_cost(actions_: list[str]) -> int:
        return sum(_action_cost(a) for a in actions_)

    def exact_paths_to(terminal: str, current: list[str]) -> list[tuple[list[str], list[str]]]:
        found: list[tuple[list[str], list[str]]] = []
        stack: list[tuple[str, list[str], list[str], int, frozenset[str]]] = [
            (root, [root], [], 0, frozenset({root}))
        ]
        while stack and len(found) < 40:
            src, path, actions_, cost, visited = stack.pop()
            if cost == target_cost:
                if src == terminal:
                    found.append((path, actions_))
                continue
            if cost > target_cost:
                continue
            for dst, action in adjacency.get(src, []):
                if dst in visited:
                    continue
                next_cost = cost + _action_cost(action)
                if next_cost > target_cost:
                    continue
                stack.append((
                    dst,
                    path + [dst],
                    actions_ + [action],
                    next_cost,
                    visited | {dst},
                ))
        current_set = set(current)
        found.sort(
            key=lambda item: (
                len(current_set & set(item[0])),
                sum(1 for a in item[1] if a != "tap"),
                -len(item[0]),
            ),
            reverse=True,
        )
        return found

    for task in tasks:
        if not isinstance(task, dict):
            continue
        path = task.get("path")
        if not isinstance(path, list) or len(path) < 2:
            continue
        norm_path = [str(p) for p in path if isinstance(p, str)]
        if len(norm_path) != len(path) or norm_path[0] != root:
            continue
        actions_now = path_actions(norm_path)
        if actions_now is not None and path_cost(actions_now) == target_cost:
            plan = task.get("edge_action_plan")
            if isinstance(plan, list) and [str(a).lower() for a in plan] == actions_now:
                continue
        terminal = norm_path[-1]
        candidates = exact_paths_to(terminal, norm_path)
        if not candidates:
            continue
        new_path, new_actions = candidates[0]
        if new_path == norm_path:
            task["edge_action_plan"] = new_actions
            task["cost_plan"] = (
                "existing graph path: "
                + " + ".join(f"1*{a}" if _action_cost(a) == 1 else f"{_action_cost(a)}*{a}" for a in new_actions)
                + f" = {target_cost}"
            )
            actions.append(
                f"synced task '{task.get('id') or 'task'}' action plan from existing edges"
            )
            continue
        task["path"] = new_path
        task["edge_action_plan"] = new_actions
        task["workflow_stages"] = [
            str((pages.get(pid) or {}).get("name") or pid)
            for pid in new_path
        ]
        task["cost_plan"] = (
            "existing graph exact route: "
            + " + ".join(f"1*{a}" if _action_cost(a) == 1 else f"{_action_cost(a)}*{a}" for a in new_actions)
            + f" = {target_cost}"
        )
        actions.append(
            f"rerouted task '{task.get('id') or 'task'}' to existing "
            f"{target_cost}-cost path ending at {terminal}"
        )
    return actions


def apply_task_blueprint_contract(
    skeleton: dict[str, Any],
    blueprints: list[dict[str, Any]] | None,
) -> list[str]:
    """Keep Stage A skeleton tasks aligned with Stage A0 task intent.

    The blueprint pass is the canonical source for user intent and evidence.
    The skeleton pass owns the app graph, path, edge actions, and cost
    checksum because those fields must stay consistent with the generated
    pages/edges. Restoring blueprint action plans during retries prevents the
    LLM from fixing graph/action mismatches.
    """
    if not blueprints or not isinstance(skeleton, dict):
        return []
    tasks = skeleton.get("tasks")
    if not isinstance(tasks, list):
        return []
    by_id = {
        str(t.get("id")): t
        for t in blueprints
        if isinstance(t, dict) and t.get("id")
    }
    actions: list[str] = []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        tid = str(task.get("id") or "")
        blueprint = by_id.get(tid)
        if not blueprint:
            continue
        changed: list[str] = []
        for key in (
            "description",
            "user_intent",
            "state_thread",
            "visible_evidence",
            "state_ledger",
        ):
            if key in blueprint and task.get(key) != blueprint.get(key):
                task[key] = copy.deepcopy(blueprint[key])
                changed.append(key)
        if changed:
            actions.append(f"task '{tid}': restored blueprint fields {changed}")
    return actions


_TASK_GRAPH_REPAIR_CODES = {
    "task-action-cost",
    "task-action-plan",
    "task-broken-hop",
    "task-circular",
    "task-auth",
    "task-input-ledger",
    "task-start",
}


def _task_ids_for_issue_codes(
    report: SkeletonReport,
    codes: set[str],
) -> set[str]:
    out: set[str] = set()
    for issue in report.issues:
        if issue.code not in codes:
            continue
        m = re.search(r"task '([^']+)'", issue.message)
        if m:
            out.add(m.group(1))
    return out


def materialize_blueprint_task_paths(
    skeleton: dict[str, Any],
    blueprints: list[dict[str, Any]] | None,
    task_ids: set[str],
    target_cost: int,
) -> list[str]:
    """Compile blueprint action plans into executable skeleton paths.

    Stage A0 blueprints are the canonical task contract: they have already
    been repaired to an exact action cost and semantically audited before page
    graph generation. When Stage A cannot keep its generated graph/path in
    sync with that contract, this compiler materializes the blueprint's own
    workflow stages as pages and wires them with the blueprint action plan.

    This is deliberately graph-level, not UI fallback. It does not add generic
    Continue buttons or category-specific special cases; Stage B still has to
    render one real visible control for each compiled edge.
    """
    if (
        not isinstance(skeleton, dict)
        or not isinstance(blueprints, list)
        or not task_ids
        or target_cost <= 0
    ):
        return []
    pages = skeleton.get("pages")
    edges = skeleton.get("edges")
    tasks = skeleton.get("tasks")
    app = skeleton.get("app") if isinstance(skeleton.get("app"), dict) else {}
    root = str(app.get("root_page") or "").strip()
    if (
        not isinstance(pages, dict)
        or not isinstance(edges, list)
        or not isinstance(tasks, list)
        or not root
        or root not in pages
    ):
        return []

    blueprint_by_id = {
        str(bp.get("id")): bp
        for bp in blueprints
        if isinstance(bp, dict) and bp.get("id")
    }
    task_by_id = {
        str(t.get("id")): t
        for t in tasks
        if isinstance(t, dict) and t.get("id")
    }
    existing_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = edge.get("from")
        dst = edge.get("to")
        if isinstance(src, str) and isinstance(dst, str):
            existing_pairs[(src, dst)] = edge

    def _unique_pid(seed: str, used: set[str]) -> str:
        base = _safe_page_id(seed)[:70] or "task_stage"
        pid = base
        suffix = 2
        while pid in used:
            pid = f"{base}_{suffix}"
            suffix += 1
        used.add(pid)
        return pid

    actions: list[str] = []
    used_ids = set(pages.keys())
    for tid in sorted(task_ids):
        task = task_by_id.get(tid)
        bp = blueprint_by_id.get(tid)
        if not isinstance(task, dict) or not isinstance(bp, dict):
            continue
        plan = bp.get("edge_action_plan")
        if not isinstance(plan, list) or not plan:
            continue
        edge_actions = [str(a or "tap").strip().lower() for a in plan]
        if sum(_action_cost(a) for a in edge_actions) != target_cost:
            continue
        stages_raw = bp.get("workflow_stages")
        stages = [
            str(s).strip()
            for s in stages_raw
            if isinstance(s, (str, int, float)) and str(s).strip()
        ] if isinstance(stages_raw, list) else []
        while len(stages) < len(edge_actions) + 1:
            stages.append(f"{tid.replace('_', ' ').title()} Step {len(stages)}")
        if len(stages) > len(edge_actions) + 1:
            stages = stages[:len(edge_actions)] + [stages[-1]]

        path = [root]
        prev_pid = root
        prev_name = str((pages.get(root) or {}).get("name") or "Home")
        for idx, action in enumerate(edge_actions, 1):
            stage_name = stages[idx] if idx < len(stages) else f"Step {idx}"
            pid = _unique_pid(f"{tid}_{idx}_{stage_name}", used_ids)
            same_screen = action in {"dropdown", "toggle", "checkbox"}
            page_name = prev_name if same_screen else stage_name
            if same_screen:
                role = (
                    f"Same-screen applied state for task '{tid}' after "
                    f"{action} on {prev_name}. Show the selected, checked, "
                    "or toggled value while preserving the same screen "
                    f"context. Stage label: {stage_name}."
                )
            elif action in {"input", "type", "text_input"}:
                role = (
                    f"Typed-value state for task '{tid}'. The concrete value "
                    "has been entered and remains visible in the same form or "
                    f"search workflow. Stage label: {stage_name}."
                )
            else:
                role = (
                    f"Task '{tid}' workflow state: {stage_name}. Preserve "
                    "the accumulated task state and expose the next real "
                    "mobile control for this workflow."
                )
            pages[pid] = {
                "name": page_name,
                "role": role,
            }
            hint = (
                f"Task '{tid}' compiled from audited blueprint stage "
                f"{idx}: {stage_name}. Required action: {action}."
            )
            pair = (prev_pid, pid)
            edge = existing_pairs.get(pair)
            if edge is None:
                edge = {"from": prev_pid, "to": pid}
                edges.append(edge)
                existing_pairs[pair] = edge
            edge["action"] = action
            edge["hint"] = hint
            if not isinstance(edge.get("control"), dict):
                component, primitive, behavior = {
                    "input": ("text field", "type", "enter_text"),
                    "type": ("text field", "type", "enter_text"),
                    "text_input": ("text field", "type", "enter_text"),
                    "dropdown": ("dropdown", "tap", "select_option"),
                    "toggle": ("switch", "tap", "toggle_state"),
                    "checkbox": ("checkbox", "tap", "check_state"),
                    "scroll_find": ("list row", "swipe", "scroll_reveal"),
                    "swipe": ("swipe area", "swipe", "navigate"),
                    "long_press": ("list row", "long_press", "navigate"),
                }.get(action, ("button", "tap", "navigate"))
                edge["control"] = {
                    "id": _safe_page_id(f"{action}_{tid}_{idx}")[:48],
                    "label": stage_name,
                    "component": component,
                    "primitive": primitive,
                    "behavior": behavior,
                }
            path.append(pid)
            prev_pid = pid
            prev_name = page_name

        task["path"] = path
        task["edge_action_plan"] = edge_actions
        task["workflow_stages"] = [
            str((pages.get(pid) or {}).get("name") or pid)
            for pid in path
        ]
        task["cost_plan"] = (
            "compiled audited blueprint graph: "
            + " + ".join(
                f"1*{a}" if _action_cost(a) == 1 else f"{_action_cost(a)}*{a}"
                for a in edge_actions
            )
            + f" = {target_cost}"
        )
        actions.append(
            f"compiled task '{tid}' blueprint into exact {target_cost}-cost graph path"
        )
    return actions


def call_skeleton_once(
    llm: LLMClient,
    prompt: str,
    out_path: str | Path,
    model: str,
) -> dict[str, Any]:
    """One LLM call → parsed skeleton dict written to disk.

    Returns the parsed dict. The caller validates with `skeleton_issues`.
    On YAML parse failure, retries once with an error-aware prompt before
    propagating — Stage A occasionally emits malformed flow-style mappings
    (e.g. `- { { from: ..., to: ... } }` double-brace) that PyYAML rejects.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[skeleton] calling {model} for skeleton-only generation")
    yaml_text = _strip_fences(llm.generate_html(prompt)).strip()
    raw_path = out_path.with_suffix(out_path.suffix + ".raw.txt")
    raw_path.write_text(yaml_text, encoding="utf-8")

    def _parse_with_dup_check(txt: str) -> Any:
        """yaml.safe_load + structural dup-key check on top-level keys.
        Stage A occasionally emits a 'reasoning patch' that re-declares
        `pages:`/`edges:`/`tasks:` near the bottom of the document; PyYAML
        silently overwrites the first block with the (incomplete) second.
        Raise a synthetic YAMLError on dup so the existing retry path fires."""
        parsed_obj = yaml.safe_load(txt)
        dups = _duplicate_top_level_keys(txt, ("pages", "edges", "tasks"))
        if dups:
            raise yaml.YAMLError(
                f"duplicate top-level key(s): {sorted(dups)} — "
                f"each of pages/edges/tasks must appear exactly once"
            )
        return parsed_obj

    try:
        parsed = _parse_with_dup_check(yaml_text)
    except yaml.YAMLError as e:
        print(f"[skeleton] YAML parse failed ({type(e).__name__}); retrying once")
        retry_prompt = _build_yaml_retry_prompt(prompt, yaml_text, e)
        retry_text = _strip_fences(llm.generate_html(retry_prompt)).strip()
        retry_raw_path = out_path.with_suffix(out_path.suffix + ".raw.retry.txt")
        retry_raw_path.write_text(retry_text, encoding="utf-8")
        try:
            parsed = _parse_with_dup_check(retry_text)
        except yaml.YAMLError as e2:
            raise ValueError(
                f"Skeleton YAML parse failed twice. "
                f"First raw: {raw_path} ({type(e).__name__}: {e}). "
                f"Retry raw: {retry_raw_path} ({type(e2).__name__}: {e2})."
            ) from e2
        yaml_text = retry_text
    if not isinstance(parsed, dict):
        raise ValueError(
            f"Skeleton response is not a YAML mapping. "
            f"Raw output: {raw_path}"
        )
    out_path.write_text(
        yaml.safe_dump(parsed, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return parsed


def _duplicate_top_level_keys(yaml_text: str, keys: tuple[str, ...]) -> set[str]:
    """Return the set of top-level keys (from `keys`) that appear more than
    once in `yaml_text` at column 0. Used to detect Stage A's occasional
    'reasoning patch' where a partial pages/edges/tasks block is appended
    after the full one — PyYAML silently keeps the last occurrence."""
    pat = re.compile(r"^(" + "|".join(re.escape(k) for k in keys) + r"):", re.MULTILINE)
    counts: dict[str, int] = {}
    for m in pat.finditer(yaml_text):
        k = m.group(1)
        counts[k] = counts.get(k, 0) + 1
    return {k for k, n in counts.items() if n > 1}


def _build_yaml_retry_prompt(
    base_prompt: str,
    prev_yaml: str,
    err: yaml.YAMLError,
) -> str:
    """Brief retry prompt focused on fixing the YAML parse error."""
    return "\n".join([
        base_prompt,
        "",
        "## RETRY — your previous output was not valid YAML",
        f"PyYAML error: {type(err).__name__}: {err}",
        "Common causes:",
        "  · flow mappings like `- { from: x, to: y }` or double-brace "
        "variants. Do not use braces; write each edge as block YAML:",
        "      - from: x",
        "        to: y",
        "        action: tap",
        "        hint: |-",
        "          tap to open y",
        "  · unquoted strings containing `:` or `#`",
        "  · indentation mixing tabs and spaces",
        "  · `pages:` / `edges:` / `tasks:` declared more than once "
        "(emit each block exactly once at the top level)",
        "Re-emit the FULL skeleton YAML from the first line. "
        "Do NOT include `elements:` blocks. Each of `pages`, `edges`, `tasks` "
        "must appear EXACTLY ONCE. Return the complete corrected YAML now.",
        "",
        "Previous (broken) output for reference:",
        "```",
        prev_yaml,
        "```",
    ])


def _exact_cost_path_candidates_block(
    skeleton: dict[str, Any] | None,
    target_cost: int,
    *,
    limit: int = 24,
) -> str:
    """Describe exact-cost root paths already present in a skeleton graph.

    This does not mutate the graph. It gives retry structural feedback so
    the LLM can choose or imitate valid routes instead of guessing arithmetic.
    """
    if not isinstance(skeleton, dict) or target_cost <= 0:
        return ""
    app = skeleton.get("app") or {}
    pages = skeleton.get("pages") or {}
    edges = skeleton.get("edges") or []
    root = str(app.get("root_page") or "").strip()
    if not root or not isinstance(pages, dict) or root not in pages:
        return ""
    if not isinstance(edges, list):
        return ""

    adjacency: dict[str, list[tuple[str, str]]] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = str(edge.get("from") or "").strip()
        dst = str(edge.get("to") or "").strip()
        if not src or not dst or src == dst:
            continue
        if src not in pages or dst not in pages:
            continue
        action = _edge_action_type(edge)
        adjacency.setdefault(src, []).append((dst, action))

    def page_label(pid: str) -> str:
        page = pages.get(pid) or {}
        name = str(page.get("name") or pid).strip()
        role = str(page.get("role") or "").strip()
        return f"{pid} ({name}" + (f"; {role}" if role else "") + ")"

    candidates: list[tuple[list[str], list[str]]] = []
    stack: list[tuple[str, list[str], list[str], int, frozenset[str]]] = [
        (root, [root], [], 0, frozenset({root}))
    ]
    while stack and len(candidates) < limit * 4:
        src, path, actions, cost, visited = stack.pop()
        if cost == target_cost:
            if len(path) > 1:
                candidates.append((path, actions))
            continue
        if cost > target_cost:
            continue
        for dst, action in adjacency.get(src, []):
            if dst in visited:
                continue
            next_cost = cost + _action_cost(action)
            if next_cost > target_cost:
                continue
            stack.append((
                dst,
                path + [dst],
                actions + [action],
                next_cost,
                visited | {dst},
            ))

    if not candidates:
        return ""

    def score(item: tuple[list[str], list[str]]) -> tuple[int, int, int]:
        path, actions = item
        non_tap = sum(1 for a in actions if a != "tap")
        sections = len({p.split("_", 1)[0] for p in path})
        return (non_tap, len(path), sections)

    candidates.sort(key=score, reverse=True)
    rows: list[str] = []
    for idx, (path, actions) in enumerate(candidates[:limit], 1):
        rows.append(
            f"{idx}. actions=[{', '.join(actions)}]; "
            f"path=[{', '.join(path)}]"
        )
        rows.append("   pages: " + " -> ".join(page_label(pid) for pid in path))
    return "\n".join(rows)


def _task_exact_cost_candidates_block(
    skeleton: dict[str, Any] | None,
    target_cost: int,
    *,
    limit_per_task: int = 6,
) -> str:
    """Task-specific exact-cost alternatives from the existing graph only."""
    if not isinstance(skeleton, dict) or target_cost <= 0:
        return ""
    app = skeleton.get("app") or {}
    pages = skeleton.get("pages") or {}
    edges = skeleton.get("edges") or []
    tasks = skeleton.get("tasks") or []
    root = str(app.get("root_page") or "").strip()
    if not root or not isinstance(pages, dict) or root not in pages:
        return ""
    if not isinstance(edges, list) or not isinstance(tasks, list):
        return ""

    adjacency: dict[str, list[tuple[str, str]]] = {pid: [] for pid in pages}
    edge_actions: dict[tuple[str, str], str] = {}
    for edge in edges:
        if not isinstance(edge, dict):
            continue
        src = str(edge.get("from") or "").strip()
        dst = str(edge.get("to") or "").strip()
        if not src or not dst or src == dst or src not in pages or dst not in pages:
            continue
        action = _edge_action_type(edge)
        adjacency.setdefault(src, []).append((dst, action))
        edge_actions[(src, dst)] = action

    def actions_for(path: list[str]) -> list[str] | None:
        out: list[str] = []
        for src, dst in zip(path, path[1:]):
            action = edge_actions.get((src, dst))
            if not action:
                return None
            out.append(action)
        return out

    def cost_of(actions: list[str] | None) -> int | None:
        if actions is None:
            return None
        return sum(_action_cost(a) for a in actions)

    def exact_candidates(
        *,
        terminal: str | None = None,
        section: str | None = None,
    ) -> list[tuple[list[str], list[str]]]:
        found: list[tuple[list[str], list[str]]] = []
        stack: list[tuple[str, list[str], list[str], int, frozenset[str]]] = [
            (root, [root], [], 0, frozenset({root}))
        ]
        while stack and len(found) < limit_per_task * 8:
            src, path, actions, cost, visited = stack.pop()
            if cost == target_cost:
                if len(path) > 1:
                    if terminal and src != terminal:
                        continue
                    if section and len(path) > 1 and path[1] != section:
                        continue
                    found.append((path, actions))
                continue
            if cost > target_cost:
                continue
            for dst, action in adjacency.get(src, []):
                if dst in visited:
                    continue
                if section and len(path) == 1 and dst != section:
                    continue
                next_cost = cost + _action_cost(action)
                if next_cost > target_cost:
                    continue
                stack.append((
                    dst,
                    path + [dst],
                    actions + [action],
                    next_cost,
                    visited | {dst},
                ))
        return found

    rows: list[str] = []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        tid = str(task.get("id") or "task")
        path = [str(p) for p in task.get("path") or [] if isinstance(p, str)]
        if len(path) < 2 or path[0] != root:
            continue
        current_actions = actions_for(path)
        current_cost = cost_of(current_actions)
        if current_cost == target_cost:
            continue
        terminal = path[-1]
        section = path[1] if len(path) > 1 else None
        same_terminal = exact_candidates(terminal=terminal)
        same_section = [] if same_terminal else exact_candidates(section=section)
        rows.append(
            f"- task {tid}: current_cost={current_cost}, "
            f"terminal={terminal}, section={section}"
        )
        if same_terminal:
            rows.append("  same-terminal exact candidates:")
            for cand_path, cand_actions in same_terminal[:limit_per_task]:
                rows.append(
                    f"    · actions=[{', '.join(cand_actions)}]; "
                    f"path=[{', '.join(cand_path)}]"
                )
        elif same_section:
            rows.append(
                "  same-section exact candidates (use only if you also update "
                "terminal proof/description consistently):"
            )
            for cand_path, cand_actions in same_section[:limit_per_task]:
                rows.append(
                    f"    · actions=[{', '.join(cand_actions)}]; "
                    f"path=[{', '.join(cand_path)}]"
                )
        else:
            rows.append(
                "  no existing exact route in this task section; redesign "
                "pages/edges in that section until one exists."
            )
    return "\n".join(rows)


def build_skeleton_retry_prompt(
    base_prompt: str,
    prev_yaml: str,
    report: SkeletonReport,
    target_cost: int,
    skeleton: dict[str, Any] | None = None,
) -> str:
    """Append structural-issue feedback for a skeleton retry.

    Targets the SAME prompt with the same difficulty contract; the LLM
    is asked to fix the listed issues rather than redesign from scratch.
    """
    lines = [
        base_prompt,
        "",
        "## RETRY — your previous skeleton had these issues:",
    ]
    for iss in report.issues[:20]:
        lines.append(f"  · {iss}")
    candidate_block = _exact_cost_path_candidates_block(skeleton, target_cost)
    task_candidate_block = _task_exact_cost_candidates_block(skeleton, target_cost)
    if task_candidate_block:
        lines.extend([
            "",
            "## TASK-SPECIFIC EXACT-COST OPTIONS IN YOUR CURRENT GRAPH",
            "These are computed from existing `edges:` only. They do not "
            "invent pages, edges, or controls. For each failing task, first "
            "try a same-terminal candidate. If only same-section candidates "
            "exist, use one only when you also update the task's terminal "
            "proof/description so the user goal remains true. If no exact "
            "route exists in the section, redesign that section's graph.",
            task_candidate_block,
        ])
    if candidate_block:
        lines.extend([
            "",
            "## EXACT-COST PATH CANDIDATES IN YOUR CURRENT GRAPH",
            "These are computed from the `edges:` you already emitted. "
            "They are not new pages or code-side repairs. Use them to "
            "understand which existing graph routes already satisfy the "
            f"{target_cost}-action budget. If one matches a task's intent, "
            "adopt it and update that task's path/edge_action_plan/"
            "workflow_stages/cost_plan. If none matches the task intent, "
            "redesign the graph so a real route like this exists.",
            candidate_block,
        ])

    lines.extend([
        "",
        f"## ACTION-COST FEEDBACK FOR THIS RETRY (target={target_cost})",
        "Create an explicit action arithmetic plan per task. The plan must "
        "sum exactly to the target and be justified by the task workflow:",
        _cost_recipe_examples(target_cost),
        f"Do not round to a nearby horizon: totals of {target_cost - 1} or "
        f"{target_cost + 1} still fail when the target is {target_cost}.",
        "",
        "For every task-action-cost issue above, preserve the task intent "
        "but freely redesign its pages, path, and edge actions. Do not keep "
        "a short/over path merely because the previous skeleton had it.",
        "Real workflow stages include filter, search-result, detail tab, form "
        "field, option picker, review, confirmation, or sibling state. Do not "
        "append generic padding pages and do not revisit pages.",
        "",
        "Re-emit the FULL skeleton YAML from the first line, fixing every "
        "listed issue. Keep the app concept intact, but task paths with "
        "action-cost or circular-path issues may be substantially redesigned:",
        f"  · For broken hops, EITHER add the missing edge to `edges:` OR "
        f"reroute the task path through edges that already exist. Path "
        f"action cost must remain EXACTLY {target_cost} cost units.",
        "  · Add or correct each task's `cost_plan` string and make it a real "
        "checksum over the adjacent edge actions in `path`.",
        "  · Add or correct each task's `edge_action_plan` list first, then "
        "make `path` and `edges:` match it exactly one hop at a time.",
        "  · For long horizons, create pages/edges whose action values match "
        "the task's own `edge_action_plan` exactly.",
        "  · For circular paths, pick a different terminal that is unique "
        "and at the right depth — do NOT revisit any page in the path.",
        "  · For action-cost mismatches, change edge `action` values or "
        "insert real intermediate pages (filter / preview / multi-step "
        "form) that carry their own role; if the path is over budget, remove "
        "an optional hop instead of changing a date/list/option selection "
        "into an input. Do NOT pad with throwaway hops.",
        "  · For unreachable pages, EITHER add an edge from a reachable "
        "page OR delete the orphan page.",
        "  · Do NOT include `elements:` blocks. This is the SKELETON pass.",
        "",
        "Return the complete corrected YAML now.",
        "",
        "Previous skeleton (for reference):",
        "```yaml",
        prev_yaml,
        "```",
    ])
    return "\n".join(lines)


_ACTION_CONTROL_MAP = {
    "input": ("text field", "type", "enter_text"),
    "type": ("text field", "type", "enter_text"),
    "text_input": ("text field", "type", "enter_text"),
    "dropdown": ("dropdown", "tap", "select_option"),
    "toggle": ("switch", "tap", "toggle_state"),
    "checkbox": ("checkbox", "tap", "check_state"),
    "scroll_find": ("list row", "swipe", "scroll_reveal"),
    "swipe": ("swipe area", "swipe", "navigate"),
    "long_press": ("list row", "long_press", "navigate"),
}


def _task_current_route(
    skeleton: dict[str, Any], tid: str
) -> tuple[dict[str, Any] | None, list[str], list[str], int]:
    """Return (task, path, per-hop actions, total cost) for a task from the
    current graph. Used to show the LLM exactly where its route stands."""
    pages = skeleton.get("pages") or {}
    edges = skeleton.get("edges") or []
    tasks = skeleton.get("tasks") or []
    edge_actions: dict[tuple[str, str], str] = {}
    if isinstance(edges, list):
        for e in edges:
            if isinstance(e, dict):
                s, d = str(e.get("from") or ""), str(e.get("to") or "")
                if s and d:
                    edge_actions[(s, d)] = _edge_action_type(e)
    task = None
    if isinstance(tasks, list):
        task = next(
            (t for t in tasks if isinstance(t, dict) and str(t.get("id")) == tid),
            None,
        )
    if not isinstance(task, dict):
        return None, [], [], 0
    path = [str(p) for p in (task.get("path") or []) if isinstance(p, str)]
    actions: list[str] = []
    for s, d in zip(path, path[1:]):
        actions.append(edge_actions.get((s, d)) or "?")
    cost = sum(_action_cost(a) for a in actions if a and a != "?")
    return task, path, actions, cost


def _per_task_repair_prompt(
    tid: str,
    task: dict[str, Any],
    root: str,
    target_cost: int,
    cur_path: list[str],
    cur_actions: list[str],
    cur_cost: int,
    page_lines: list[str],
    candidates_block: str,
) -> str:
    """Focused single-task repair prompt: tell the LLM exactly what is wrong
    with THIS one task and ask it to redesign only this task's route to the
    exact action cost. The LLM owns the design; code only splices it in."""
    desc = str(task.get("description") or task.get("goal") or "").strip()
    proof = str(
        task.get("visible_evidence") or task.get("terminal_proof") or ""
    ).strip()
    cur_route = " -> ".join(cur_path or [])
    hop_detail = ", ".join(f"{a}({_action_cost(a)})" for a in (cur_actions or []))
    gap = target_cost - cur_cost
    gap_str = (
        f"{abs(gap)} too few" if gap > 0 else f"{abs(gap)} too many"
        if gap < 0 else "off"
    )
    # PRECISE EDIT (mirrors the blueprint surgical retry): keep the current
    # route and make the SMALLEST change to hit the target, rather than
    # redesigning the whole route — a full redesign over/undershoots (e.g. asks
    # for 16, returns 17) and never converges.
    if gap > 0:
        fix_instr = (
            f"- MAKE THE SMALLEST EDIT — keep the current route's hops EXACTLY "
            f"as they are and APPEND {gap} more 1-cost hop(s) just before the "
            f"terminal proof. Each appended hop is a real small finishing step "
            "(review the summary, confirm, continue, or select one more "
            f"option), never a bare repeated tap. Do NOT redesign or reorder "
            f"the existing hops; only add {gap}. New total cost = {target_cost}."
        )
    elif gap < 0:
        fix_instr = (
            f"- MAKE THE SMALLEST EDIT — keep the current route and REMOVE "
            f"EXACTLY {abs(gap)} of the 1-cost (tap) hops (drop the least "
            "essential review/continue hop). Do NOT redesign the rest. "
            f"New total cost = {target_cost}."
        )
    else:
        fix_instr = (
            "- The route already costs the target; reproduce it unchanged."
        )
    # Structural defects (page revisit / auth-page routing) are NOT cost gaps —
    # the cost-only "keep the hops unchanged" instruction would preserve them,
    # which is exactly why task-circular / task-auth never converged. Detect
    # them from the current route and instruct a targeted rewire that removes
    # the defect while holding the exact action cost.
    _path = cur_path or []
    _dupes = sorted({p for p in _path if _path.count(p) > 1})
    _auths = [p for p in _path if _is_auth_page(p)]
    struct_instr = ""
    if _dupes or _auths:
        _parts: list[str] = []
        if _dupes:
            _parts.append(
                f"the route REVISITS {_dupes} — every page in the route MUST be "
                "UNIQUE; replace each repeated visit with a DISTINCT page that "
                "advances the task and end on a new, more specific terminal "
                "screen, never back at an earlier page"
            )
        if _auths:
            _parts.append(
                f"the route passes through AUTH page(s) {_auths} — the app is "
                "already past login, so the route MUST contain NO login / "
                "signup / password / verification page; reroute the same task "
                "through normal feature pages"
            )
        struct_instr = (
            "- CRITICAL STRUCTURAL FIX (do this FIRST — it OVERRIDES 'keep the "
            "hops unchanged'): "
            + "; ".join(_parts)
            + f". Rewire ONLY the flagged hops and keep the total action cost "
            f"EXACTLY {target_cost}."
        )
    lines = [
        f"You are repairing ONE task in a mobile-app screen graph. Fix ONLY "
        f"task '{tid}'. Return STRICT JSON only — no prose, no code fences.",
        "",
        f"Task intent: {desc or '(keep the current intent)'}",
        f"Terminal proof to preserve: {proof or '(keep the current terminal screen)'}",
        f"Root / start page id: {root}",
        "",
        "## THE PROBLEM",
        f"This task's route must cost EXACTLY {target_cost} agent actions, but "
        f"it currently costs {cur_cost} ({gap_str}).",
        f"Current route: {cur_route or '(none)'}",
        f"Current per-hop actions: [{hop_detail}]",
        "",
        "## ACTION COST MODEL (your hop costs must sum to the target EXACTLY)",
        "  tap / long_press / swipe / toggle / checkbox = 1",
        "  dropdown / scroll_find = 2",
        "  input (type text) = 3",
        "",
        "## EXACT-COST ROUTE OPTIONS ALREADY IN THE GRAPH",
        "Prefer reusing these real pages when one matches this task's intent:",
        candidates_block or "  (none precomputed; design a real route below)",
        "",
        "## PAGES YOU MAY REUSE (page_id: name — role)",
        *(page_lines[:120] or ["  (none)"]),
        "",
        "## HOW TO FIX (smallest edit to the CURRENT route — do not redesign)",
        *([struct_instr] if struct_instr else []),
        fix_instr,
        "- Output the FULL hop list = the current hops (unchanged) with your "
        "minimal add/remove applied, so the JSON below is the complete route.",
        "- Prefer reusing existing pages by their page_id where they fit.",
        "- Add a NEW page only for a genuinely new state (give it a real name "
        "and a one-line role).",
        "- Use `input` ONLY for a free-text value the user types (a name, "
        "note, amount, or search query); for every input hop give its "
        "`typed_value`. For choosing a DATE/TIME, an option, or a list row, "
        "use tap / dropdown / scroll_find — NEVER input.",
        "- Do NOT change any other task. Do NOT rename or repurpose pages that "
        "other tasks depend on.",
        f"- The sum of action costs over your hops MUST equal EXACTLY "
        f"{target_cost}.",
        "",
        "## OUTPUT SCHEMA (JSON)",
        '{ "hops": [',
        '    {"action": "tap|input|dropdown|toggle|checkbox|scroll_find|swipe|long_press",',
        '     "page_id": "<existing page_id to reuse OR a new snake_case id>",',
        '     "page_name": "<screen name>",',
        '     "page_role": "<one-line role; REQUIRED only when the page is new>",',
        '     "typed_value": "<the concrete value entered; REQUIRED only when action is input>"},',
        "    ...",
        "] }",
        "Each hop's page_id is the DESTINATION of that hop; the first hop "
        f"starts FROM the root page '{root}'.",
    ]
    return "\n".join(lines)


def repair_failing_tasks_via_llm(
    skeleton: dict[str, Any],
    llm: LLMClient,
    difficulty: dict[str, Any] | None,
    task_ids: set[str],
    target_cost: int,
    model: str,
    blueprints: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Per-failing-task LLM repair.

    For each failing task, freeze the rest of the graph and ask the LLM to
    redesign ONLY that task's route to the exact action cost, then splice its
    chosen route back into the graph. Unlike ``materialize_blueprint_task_paths``
    (which compiles a deterministic path), the route DESIGN — which pages to
    reuse, which actions, which new states — stays the LLM's, so tasks read
    naturally. Code only wires pages/edges/controls (plumbing, not content).

    Returns a log of repaired tasks. Tasks whose returned plan does not hit the
    exact cost are left untouched for the next retry.
    """
    if not isinstance(skeleton, dict) or not task_ids or target_cost <= 0:
        return []
    pages = skeleton.get("pages")
    edges = skeleton.get("edges")
    tasks = skeleton.get("tasks")
    app = skeleton.get("app") if isinstance(skeleton.get("app"), dict) else {}
    root = str(app.get("root_page") or "").strip()
    if (
        not isinstance(pages, dict)
        or not isinstance(edges, list)
        or not isinstance(tasks, list)
        or not root
        or root not in pages
    ):
        return []
    task_by_id = {
        str(t.get("id")): t
        for t in tasks
        if isinstance(t, dict) and t.get("id")
    }
    blueprint_by_id = {
        str(bp.get("id")): bp
        for bp in (blueprints or [])
        if isinstance(bp, dict) and bp.get("id")
    }
    existing_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for e in edges:
        if isinstance(e, dict):
            s, d = e.get("from"), e.get("to")
            if isinstance(s, str) and isinstance(d, str):
                existing_pairs[(s, d)] = e
    candidates_block = _task_exact_cost_candidates_block(skeleton, target_cost)
    page_lines = [
        f"  {pid}: {str(p.get('name') or pid)[:40]} — {str(p.get('role') or '')[:90]}"
        for pid, p in pages.items()
        if isinstance(p, dict)
    ]
    used_ids = set(pages.keys())

    def _unique_pid(seed: str) -> str:
        base = _safe_page_id(seed)[:70] or "task_stage"
        pid = base
        suffix = 2
        while pid in used_ids:
            pid = f"{base}_{suffix}"
            suffix += 1
        used_ids.add(pid)
        return pid

    actions_log: list[str] = []
    for tid in sorted(task_ids):
        task = task_by_id.get(tid)
        if not isinstance(task, dict):
            continue
        _, cur_path, cur_actions, cur_cost = _task_current_route(skeleton, tid)
        prompt = _per_task_repair_prompt(
            tid, task, root, target_cost,
            cur_path, cur_actions, cur_cost, page_lines, candidates_block,
        )
        try:
            # Sample (temp>0) so successive retries explore different routes
            # instead of repeating the same greedy near-miss.
            _t = max(getattr(llm, "temperature", 0.0) or 0.0, 0.7)
            _prev, llm.temperature = llm.temperature, _t
            try:
                raw = _strip_fences(llm.generate_html(prompt)).strip()
            finally:
                llm.temperature = _prev
        except Exception as e:
            print(f"[skeleton] per-task repair LLM call failed for {tid}: "
                  f"{type(e).__name__}: {e}")
            continue
        parsed: Any = None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            try:
                parsed = yaml.safe_load(raw)
            except Exception:
                parsed = None
        hops = None
        if isinstance(parsed, dict):
            hops = parsed.get("hops") or parsed.get("route") or parsed.get("path")
        elif isinstance(parsed, list):
            hops = parsed
        if not isinstance(hops, list) or not hops:
            print(f"[skeleton] per-task repair: {tid} returned no usable hops")
            continue
        plan_actions = [
            str((h or {}).get("action") or "tap").strip().lower()
            for h in hops
            if isinstance(h, dict)
        ]
        got = sum(_action_cost(a) for a in plan_actions) if plan_actions else 0
        if not plan_actions or got != target_cost:
            print(f"[skeleton] per-task repair: {tid} plan cost {got} != "
                  f"target {target_cost}; leaving for next retry")
            continue

        # Splice the LLM-chosen route into the graph (plumbing only).
        path = [root]
        prev_pid = root
        prev_name = str((pages.get(root) or {}).get("name") or "Home")
        typed_values: list[str] = []
        for idx, h in enumerate(hops, 1):
            if not isinstance(h, dict):
                continue
            action = str(h.get("action") or "tap").strip().lower()
            req_pid = str(h.get("page_id") or "").strip()
            same_screen = action in {"dropdown", "toggle", "checkbox"}
            is_input = action in {"input", "type", "text_input"}
            typed_value = str(h.get("typed_value") or "").strip()
            if is_input and not typed_value:
                typed_value = f"{tid.replace('_', ' ')} value {idx}"
            if is_input:
                typed_values.append(typed_value)
            if req_pid and req_pid in pages and not same_screen and req_pid != prev_pid:
                pid = req_pid  # reuse an existing real page
            else:
                seed = req_pid or f"{tid}_{idx}_{h.get('page_name') or action}"
                pid = _unique_pid(seed)
                name = str(
                    h.get("page_name") or (prev_name if same_screen else seed)
                )[:60]
                # Roles must satisfy the same-screen / typed-value validators so
                # the splice does not introduce task-state-target / input-
                # semantics issues that would force a whole-graph re-emit.
                if same_screen:
                    name = prev_name
                    role = (
                        f"Same-screen applied state for task '{tid}' after "
                        f"{action} on {prev_name}. Show the selected, checked, "
                        "or toggled value while preserving the same screen "
                        "context (same-screen state)."
                    )
                elif is_input:
                    role = (
                        f"Typed-value form state for task '{tid}': the value "
                        f"'{typed_value}' has been entered and remains visible "
                        "in the same input field/form."
                    )
                else:
                    role = str(h.get("page_role") or "").strip() or (
                        f"Task '{tid}' workflow state {idx}. Preserve the "
                        "accumulated task state and expose the next real "
                        "mobile control for this workflow."
                    )
                pages[pid] = {"name": name, "role": role}
            pair = (prev_pid, pid)
            edge = existing_pairs.get(pair)
            if edge is None:
                edge = {"from": prev_pid, "to": pid}
                edges.append(edge)
                existing_pairs[pair] = edge
            edge["action"] = action
            edge["hint"] = (
                f"Task '{tid}' step {idx} (LLM-repaired route). "
                f"Required action: {action}."
                + (f" Typed value: {typed_value}." if is_input else "")
            )
            # An input edge must expose its typed value so the input-semantics
            # validator (and the simulator's matcher) can see it.
            if is_input:
                edge["match"] = typed_value
            if not isinstance(edge.get("control"), dict):
                comp, prim, beh = _ACTION_CONTROL_MAP.get(
                    action, ("button", "tap", "navigate")
                )
                edge["control"] = {
                    "id": _safe_page_id(f"{action}_{tid}_{idx}")[:48],
                    "label": str(h.get("page_name") or action)[:40],
                    "component": comp,
                    "primitive": prim,
                    "behavior": beh,
                }
                if is_input:
                    edge["control"]["value"] = typed_value
            path.append(pid)
            prev_pid = pid
            prev_name = str((pages.get(pid) or {}).get("name") or pid)

        # Reconcile the task's input ledger with the new route so typed_actions
        # never exceed typed_values (task-input-ledger). Update the matching
        # blueprint's ledger too: apply_task_blueprint_contract copies the
        # blueprint's state_ledger back onto the task after this, so both must
        # agree or the contract would clobber this reconciliation.
        new_typed = typed_values if typed_values else []
        for holder in (task, blueprint_by_id.get(tid)):
            if not isinstance(holder, dict):
                continue
            ledger = holder.get("state_ledger")
            if not isinstance(ledger, dict):
                ledger = {}
                holder["state_ledger"] = ledger
            ledger["typed_values"] = list(new_typed)

        task["path"] = path
        task["edge_action_plan"] = plan_actions
        task["workflow_stages"] = [
            str((pages.get(pid) or {}).get("name") or pid) for pid in path
        ]
        task["cost_plan"] = (
            "LLM-repaired exact route: "
            + " + ".join(
                f"1*{a}" if _action_cost(a) == 1 else f"{_action_cost(a)}*{a}"
                for a in plan_actions
            )
            + f" = {target_cost}"
        )
        actions_log.append(
            f"LLM-repaired task '{tid}' route to exact {target_cost}-cost "
            f"({len(plan_actions)} hops)"
        )
    return actions_log


def skeleton_repair_loop(
    skeleton: dict[str, Any],
    llm: LLMClient,
    base_prompt: str,
    out_path: str | Path,
    model: str,
    difficulty: dict[str, Any] | None,
    task_blueprints: list[dict[str, Any]] | None = None,
    max_retries: int = 3,
) -> tuple[dict[str, Any], SkeletonReport]:
    """Iteratively repair skeleton issues by re-prompting the LLM.

    Returns (final_skeleton_dict, final_report). The final skeleton is
    written to ``out_path`` regardless of pass/fail so callers can
    inspect.
    """
    out_path = Path(out_path)
    diff = repair_difficulty_dict(difficulty) if difficulty is not None else {}
    target_path = int(diff.get("task_path") or int(diff.get("max_task_path", 8)) + 1)
    target_cost = int(diff.get("max_task_path", max(1, target_path - 1)))

    def _auto_repair_and_persist(sk: dict[str, Any]) -> None:
        contract_actions = apply_task_blueprint_contract(sk, task_blueprints)
        actions = auto_repair_skeleton(
            sk,
            repair_task_paths=False,
            target_cost=target_cost,
        )
        actions = contract_actions + actions
        if not actions:
            return
        for a in actions:
            print(f"[skeleton] auto-repair: {a}")
        out_path.write_text(
            yaml.safe_dump(sk, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    _auto_repair_and_persist(skeleton)
    report = skeleton_issues(skeleton, difficulty)
    for attempt in range(1, max_retries + 1):
        if report.passed:
            break
        n = len(report.issues)
        print(f"[skeleton] retry {attempt}/{max_retries} — {n} issue(s) to fix")
        for iss in report.issues[:8]:
            print(f"  · {iss}")

        # 1) Task cost/plan issues → SURGICAL per-task LLM repair. The blueprint
        #    already guarantees an exact target-cost plan; when the skeleton
        #    graph under-realizes it (builds 13-14 of a 16 contract), freeze the
        #    rest of the graph and let the LLM redesign ONLY each failing task's
        #    route, then splice it back. A whole-graph re-emit just re-rolls the
        #    same shortfall on all tasks at once; fixing only the off task (the
        #    same surgical move that converged the blueprint) is what works.
        task_ids = _task_ids_for_issue_codes(report, _TASK_GRAPH_REPAIR_CODES)
        if task_ids:
            repaired = repair_failing_tasks_via_llm(
                skeleton, llm, difficulty, task_ids, target_cost, model,
                blueprints=task_blueprints,
            )
            for a in repaired:
                print(f"[skeleton] per-task repair: {a}")
            if repaired:
                _auto_repair_and_persist(skeleton)
                out_path.write_text(
                    yaml.safe_dump(skeleton, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                report = skeleton_issues(skeleton, difficulty)
                if report.passed:
                    break

        # 2) Non-task structural issues (orphans, density, reachability) →
        #    whole-graph re-emit. Skipped in the common cost-only case.
        if not any(
            iss.code not in _TASK_GRAPH_REPAIR_CODES for iss in report.issues
        ):
            continue
        prev_yaml = out_path.read_text(encoding="utf-8")
        retry_prompt = build_skeleton_retry_prompt(
            base_prompt, prev_yaml, report, target_cost, skeleton,
        )
        try:
            # Sample on retries (see blueprint loop) so a deterministic greedy
            # failure (e.g. repeated exact-cost shortfall) can be escaped.
            _sk_temp = max(getattr(llm, "temperature", 0.0) or 0.0, 0.7)
            _prev_temp, llm.temperature = llm.temperature, _sk_temp
            try:
                skeleton = call_skeleton_once(llm, retry_prompt, out_path, model)
            finally:
                llm.temperature = _prev_temp
        except Exception as e:
            print(f"[skeleton] retry {attempt} call failed: "
                  f"{type(e).__name__}: {e}")
            return skeleton, report
        _auto_repair_and_persist(skeleton)
        report = skeleton_issues(skeleton, difficulty)
    if (
        not report.passed
        and task_blueprints
        and any(iss.code in _TASK_GRAPH_REPAIR_CODES for iss in report.issues)
    ):
        repair_ids = _task_ids_for_issue_codes(report, _TASK_GRAPH_REPAIR_CODES)
        actions = materialize_blueprint_task_paths(
            skeleton,
            task_blueprints,
            repair_ids,
            target_cost,
        )
        if actions:
            for a in actions:
                print(f"[skeleton] auto-repair: {a}")
            # Re-run the existing normalizer/orphan cleanup after compiling
            # blueprint paths, then persist the executable skeleton.
            actions2 = auto_repair_skeleton(
                skeleton,
                repair_task_paths=False,
                target_cost=target_cost,
            )
            for a in actions2:
                print(f"[skeleton] auto-repair: {a}")
            out_path.write_text(
                yaml.safe_dump(skeleton, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
            report = skeleton_issues(skeleton, difficulty)
    return skeleton, report


def skeleton_issues(
    skeleton: dict[str, Any],
    difficulty: dict[str, Any] | None = None,
) -> SkeletonReport:
    """Validate a skeleton dict against structural constraints only.

    Element-level rules (label honesty, input shapes, rendered density) are
    checked downstream after Stage B and rendering.
    """
    issues: list[SkeletonIssue] = []

    # 1. Top-level shape
    if not isinstance(skeleton, dict):
        issues.append(SkeletonIssue("schema", "skeleton is not a mapping"))
        return SkeletonReport(issues=issues)
    app = skeleton.get("app") or {}
    pages = skeleton.get("pages") or {}
    edges = skeleton.get("edges") or []
    tasks = skeleton.get("tasks") or []
    if not isinstance(pages, dict) or not pages:
        issues.append(SkeletonIssue("schema", "missing or empty `pages:` mapping"))
    if not isinstance(edges, list):
        issues.append(SkeletonIssue("schema", "`edges:` is not a list"))
        edges = []
    if not isinstance(tasks, list):
        issues.append(SkeletonIssue("schema", "`tasks:` is not a list"))
        tasks = []

    page_ids: set[str] = set(pages.keys()) if isinstance(pages, dict) else set()
    root = app.get("root_page") if isinstance(app, dict) else None
    start_policy = _task_start_policy(skeleton)
    if not root or root not in page_ids:
        issues.append(SkeletonIssue(
            "root", f"`app.root_page` ({root!r}) missing or not in pages"
        ))
    if isinstance(app, dict) and app.get("task_start_policy") not in {"root", "reachable"}:
        issues.append(SkeletonIssue(
            "task-start-policy",
            "`app.task_start_policy` must be either 'reachable' or 'root'"
        ))

    # 2. Validate pages have name + role
    if isinstance(pages, dict):
        for pid, page in pages.items():
            if not isinstance(page, dict):
                issues.append(SkeletonIssue(
                    "page-shape", f"page '{pid}' is not a mapping"
                ))
                continue
            if not page.get("name"):
                issues.append(SkeletonIssue(
                    "page-shape", f"page '{pid}' missing `name`"
                ))
            if not page.get("role"):
                issues.append(SkeletonIssue(
                    "page-shape", f"page '{pid}' missing `role`"
                ))
            if "elements" in page:
                issues.append(SkeletonIssue(
                    "skeleton-only",
                    f"page '{pid}' includes `elements:` — Stage A must "
                    f"emit pages WITHOUT elements"
                ))

    # 3. Validate edges and build adjacency
    adjacency: dict[str, set[str]] = {pid: set() for pid in page_ids}
    edge_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    control_ids_by_src: dict[str, set[str]] = {}
    outgoing_edges_by_src: dict[str, list[dict[str, Any]]] = {}
    for i, e in enumerate(edges):
        if not isinstance(e, dict):
            issues.append(SkeletonIssue(
                "edge-shape", f"edges[{i}] is not a mapping: {e!r}"
            ))
            continue
        src = e.get("from")
        dst = e.get("to")
        if not src or not dst:
            issues.append(SkeletonIssue(
                "edge-shape", f"edges[{i}] missing `from`/`to`: {e!r}"
            ))
            continue
        if src not in page_ids:
            issues.append(SkeletonIssue(
                "edge-ref", f"edges[{i}] from='{src}' not in pages"
            ))
            continue
        if dst not in page_ids:
            issues.append(SkeletonIssue(
                "edge-ref", f"edges[{i}] to='{dst}' not in pages"
            ))
            continue
        if src == dst:
            issues.append(SkeletonIssue(
                "edge-self-loop", f"edges[{i}] self-loop on '{src}'"
            ))
            continue
        action = _edge_action_type(e)
        if action in {"dropdown", "scroll_find"}:
            replacement = (
                "tap the closed picker, then tap the visible option"
                if action == "dropdown" else
                "swipe to a scrolled same-list state, then tap the row"
            )
            issues.append(SkeletonIssue(
                "edge-physical-action",
                f"edges[{i}] {src}->{dst} uses abstract action "
                f"{action!r}. Stage A must model physical mobile "
                f"transitions instead: {replacement}."
            ))
        if action in {"dropdown", "toggle", "checkbox"}:
            src_page = pages.get(src) if isinstance(pages, dict) else {}
            dst_page = pages.get(dst) if isinstance(pages, dict) else {}
            if not _same_screen_state_intent(src_page, dst_page):
                issues.append(SkeletonIssue(
                    "edge-state-target",
                    f"edges[{i}] {src}->{dst} action '{action}' must target "
                    "an applied same-screen state page. Preserve the same "
                    "screen title/context on the target; use a separate tap "
                    "edge for review/detail/navigation."
                ))
        control = _edge_control(e)
        if control is None:
            issues.append(SkeletonIssue(
                "edge-control",
                f"edges[{i}] {src}->{dst} missing `control:` block. "
                "Stage A must declare the exact visible control that Stage B "
                "will render for this edge."
            ))
        else:
            cid = str(control.get("id") or "").strip()
            label = str(control.get("label") or "").strip()
            component = str(
                control.get("component") or control.get("kind") or ""
            ).strip()
            primitive = str(control.get("primitive") or "").strip().lower()
            behavior = str(control.get("behavior") or "").strip().lower()
            if not cid:
                issues.append(SkeletonIssue(
                    "edge-control",
                    f"edges[{i}] {src}->{dst} control missing id"
                ))
            else:
                seen = control_ids_by_src.setdefault(str(src), set())
                if cid in seen:
                    issues.append(SkeletonIssue(
                        "edge-control",
                        f"edges[{i}] {src}->{dst} duplicate control id "
                        f"'{cid}' on source page '{src}'"
                    ))
                seen.add(cid)
            if not label:
                issues.append(SkeletonIssue(
                    "edge-control",
                    f"edges[{i}] {src}->{dst} control missing label"
                ))
            if not component:
                issues.append(SkeletonIssue(
                    "edge-control",
                    f"edges[{i}] {src}->{dst} control missing component"
                ))
            if action == "dropdown":
                options = [
                    str(v).strip()
                    for v in (control.get("options") or [])
                    if str(v).strip()
                ]
                match = str(control.get("match") or "").strip()
                if len(options) < 2:
                    issues.append(SkeletonIssue(
                        "edge-control",
                        f"edges[{i}] {src}->{dst} dropdown control must "
                        "declare at least two semantic options in "
                        "`control.options`"
                    ))
                if not match:
                    issues.append(SkeletonIssue(
                        "edge-control",
                        f"edges[{i}] {src}->{dst} dropdown control missing "
                        "`control.match` selected value"
                    ))
                elif options and match not in options:
                    issues.append(SkeletonIssue(
                        "edge-control",
                        f"edges[{i}] {src}->{dst} dropdown control match "
                        f"{match!r} is not present in control.options"
                    ))
            if primitive not in _CONTROL_PRIMITIVES:
                issues.append(SkeletonIssue(
                    "edge-control",
                    f"edges[{i}] {src}->{dst} control primitive "
                    f"{primitive!r} must be one of "
                    f"{sorted(_CONTROL_PRIMITIVES)}"
                ))
            if behavior not in _CONTROL_BEHAVIORS:
                issues.append(SkeletonIssue(
                    "edge-control",
                    f"edges[{i}] {src}->{dst} control behavior "
                    f"{behavior!r} must be one of "
                    f"{sorted(_CONTROL_BEHAVIORS)}"
                ))
        adjacency[src].add(dst)
        edge_by_pair[(src, dst)] = e
        outgoing_edges_by_src.setdefault(str(src), []).append(e)

    # 3b. Compound picker closure. If Stage A declares a closed control that
    # opens a picker/menu/sheet, the opened page must expose every declared
    # option as its own physical tap edge to a selected-value state. This keeps
    # online RL exploration from seeing half-wired dropdowns or menus.
    for i, e in enumerate(edges):
        if not isinstance(e, dict):
            continue
        control = _edge_control(e)
        if not isinstance(control, dict):
            continue
        behavior = str(control.get("behavior") or "").strip().lower()
        if behavior != "open_picker":
            continue
        src = str(e.get("from") or "")
        dst = str(e.get("to") or "")
        options = [
            str(v).strip()
            for v in (control.get("options") or [])
            if str(v).strip()
        ]
        if len(options) < 2:
            issues.append(SkeletonIssue(
                "picker-closure",
                f"edges[{i}] {src}->{dst} opens a picker but "
                "control.options has fewer than two choices"
            ))
            continue
        option_edges = outgoing_edges_by_src.get(dst, [])
        labels: set[str] = set()
        for oe in option_edges:
            oc = _edge_control(oe)
            if not isinstance(oc, dict):
                continue
            if _edge_action_type(oe) != "tap":
                continue
            for key in ("label", "match"):
                value = str(oc.get(key) or "").strip()
                if value:
                    labels.add(value)
        missing = [opt for opt in options if opt not in labels]
        if missing:
            issues.append(SkeletonIssue(
                "picker-closure",
                f"picker opened by edge {src}->{dst} is missing option "
                f"tap edge(s) for {missing}. The open picker page must "
                "route every visible option to its own selected-state page."
            ))

    # 4. Reachability — every page reachable from root_page via edges
    reachable: set[str] = set()
    if root and root in page_ids:
        reachable = {root}
        frontier = [root]
        while frontier:
            cur = frontier.pop()
            for nxt in adjacency.get(cur, ()):
                if nxt not in reachable:
                    reachable.add(nxt)
                    frontier.append(nxt)
        orphans = (page_ids - reachable) - {GENERIC_DETAIL_PID}
        if orphans:
            sample = ", ".join(sorted(orphans)[:6])
            issues.append(SkeletonIssue(
                "reachability",
                f"{len(orphans)} page(s) unreachable from root_page "
                f"'{root}' via edges. Sample: [{sample}]"
            ))

    # 5. Task structural checks
    if difficulty is not None:
        diff = repair_difficulty_dict(difficulty)
        target_count = int(diff.get("task_count", 4))
        target_path = int(diff.get("task_path") or int(diff.get("max_task_path", 8)) + 1)
        target_cost = int(diff.get("max_task_path", max(1, target_path - 1)))
        actual_count = len(tasks)
        if actual_count != target_count:
            issues.append(SkeletonIssue(
                "task-count",
                f"task_count: emitted {actual_count}, expected EXACTLY "
                f"{target_count}"
            ))
        seen_endings: set[tuple[str, str]] = set()
        for t in tasks:
            tid = t.get("id", "?") if isinstance(t, dict) else "?"
            path = t.get("path") if isinstance(t, dict) else None
            if not isinstance(path, list) or not path:
                issues.append(SkeletonIssue(
                    "task-shape",
                    f"task '{tid}' missing or empty `path`"
                ))
                continue
            # All page refs valid
            bad = [p for p in path if p not in page_ids]
            if bad:
                issues.append(SkeletonIssue(
                    "task-missing-pages",
                    f"task '{tid}' references missing pages {bad}"
                ))
                continue
            # Episode start policy
            if start_policy == "root" and root and path[0] != root:
                issues.append(SkeletonIssue(
                    "task-start",
                    f"task '{tid}' starts at '{path[0]}' instead of "
                    f"root_page '{root}'"
                ))
            elif start_policy == "reachable" and path[0] not in reachable:
                issues.append(SkeletonIssue(
                    "task-start",
                    f"task '{tid}' starts at unreachable page '{path[0]}' "
                    f"from root_page '{root}'"
                ))
            # Circular paths
            if len(set(path)) != len(path):
                dupes = sorted({p for p in path if path.count(p) > 1})
                issues.append(SkeletonIssue(
                    "task-circular",
                    f"task '{tid}' revisits {dupes} (circular)"
                ))
            # Auth pages
            auths = [p for p in path if _is_auth_page(p)]
            if auths:
                issues.append(SkeletonIssue(
                    "task-auth",
                    f"task '{tid}' routes through auth pages {auths}"
                ))
            # Every hop covered by edges
            broken = []
            action_cost = 0
            action_steps: list[str] = []
            actual_actions: list[str] = []
            ledger = t.get("state_ledger") if isinstance(t.get("state_ledger"), dict) else {}
            typed_values = ledger.get("typed_values") if isinstance(ledger, dict) else []
            typed_budget = len(typed_values) if isinstance(typed_values, list) else 0
            typed_actions = 0
            for i in range(len(path) - 1):
                src, dst = path[i], path[i + 1]
                if dst not in adjacency.get(src, set()):
                    broken.append((src, dst))
                else:
                    edge = edge_by_pair[(src, dst)]
                    action = _edge_action_type(edge)
                    cost = _edge_action_cost(edge)
                    action_cost += cost
                    action_steps.append(f"{src}->{dst}:{action}({cost})")
                    actual_actions.append(action)
                    if action in {"dropdown", "toggle", "checkbox"}:
                        src_page = pages.get(src) or {}
                        dst_page = pages.get(dst) or {}
                        if not _same_screen_state_intent(src_page, dst_page):
                            issues.append(SkeletonIssue(
                                "task-state-target",
                                f"task '{tid}' {action} edge {src}->{dst} "
                                "does not land on an applied same-screen "
                                "state. The target page must preserve the "
                                "same screen title/context and show only the "
                                "selected/checked/toggled value change; use "
                                "a later tap CTA for review/detail/navigation."
                            ))
                    if action in {"input", "type", "text_input"}:
                        typed_actions += 1
                        src_page = pages.get(src) or {}
                        dst_page = pages.get(dst) or {}
                        edge_text = " ".join([
                            src,
                            dst,
                            str(src_page.get("name") or ""),
                            str(src_page.get("role") or ""),
                            str(dst_page.get("name") or ""),
                            str(dst_page.get("role") or ""),
                            str(edge.get("hint") or ""),
                        ])
                        date_edge_text = " ".join([
                            str(src_page.get("name") or ""),
                            str(edge.get("hint") or ""),
                        ])
                        if not (
                            _edge_typed_value(edge)
                            or _has_typed_value_intent(edge_text)
                        ):
                            issues.append(SkeletonIssue(
                                "task-input-semantics",
                                f"task '{tid}' input edge {src}->{dst} "
                                "does not expose a typed/search/form value "
                                "in its page roles or edge hint; selecting "
                                "rows/cards/tabs/details must be tap or "
                                "scroll_find, not input"
                            ))
                        elif _is_date_typed_edge(edge, date_edge_text):
                            issues.append(SkeletonIssue(
                                "task-input-semantics",
                                f"task '{tid}' input edge {src}->{dst} "
                                "looks like a date/time/due-date picker. "
                                "Mobile date/time values must be selected "
                                "from visible picker controls and Apply/Done, "
                                "not typed into a text field."
                            ))
            if typed_actions > typed_budget:
                issues.append(SkeletonIssue(
                    "task-input-ledger",
                    f"task '{tid}' has {typed_actions} input action(s) but "
                    f"only {typed_budget} typed value(s) in "
                    "`state_ledger.typed_values`. Every input must type a "
                    "concrete user-known value from the ledger; selected "
                    "options, dates, rows, toggles, and checkboxes must use "
                    "their own non-input action types."
                ))
            if broken:
                hops = ", ".join(f"{a}→{b}" for a, b in broken[:4])
                issues.append(SkeletonIssue(
                    "task-broken-hop",
                    f"task '{tid}' has hop(s) without matching edge: "
                    f"[{hops}]"
                ))
            if not broken and action_cost != target_cost:
                delta = target_cost - action_cost
                direction = "short" if delta > 0 else "over"
                issues.append(SkeletonIssue(
                    "task-action-cost",
                    f"task '{tid}' action cost {action_cost} != target "
                    f"{target_cost} ({direction} by {abs(delta)}). "
                    f"Current edge costs: {'; '.join(action_steps)}. "
                    f"Redesign pages/edges so cost_plan exactly equals "
                    f"{target_cost}. Path={path}"
                ))
            plan = t.get("edge_action_plan") if isinstance(t, dict) else None
            if not isinstance(plan, list) or not all(isinstance(a, str) for a in plan):
                issues.append(SkeletonIssue(
                    "task-action-plan",
                    f"task '{tid}' missing `edge_action_plan` list"
                ))
            elif not broken:
                norm_plan = [str(a).strip().lower() for a in plan]
                if len(norm_plan) != len(path) - 1:
                    issues.append(SkeletonIssue(
                        "task-action-plan",
                        f"task '{tid}' edge_action_plan length {len(norm_plan)} "
                        f"!= path hops {len(path) - 1}"
                    ))
                elif norm_plan != actual_actions:
                    issues.append(SkeletonIssue(
                        "task-action-plan",
                        f"task '{tid}' edge_action_plan {norm_plan} does not "
                        f"match edge actions {actual_actions}"
                    ))
            # (penultimate, terminal) must be unique across tasks
            if len(path) >= 2:
                ending = (path[-2], path[-1])
                if ending in seen_endings:
                    issues.append(SkeletonIssue(
                        "task-ending-dup",
                        f"task '{tid}' shares ending pair "
                        f"({path[-2]} → {path[-1]}) with an earlier task"
                    ))
                seen_endings.add(ending)

    return SkeletonReport(
        issues=issues,
        page_count=len(page_ids),
        edge_count=len([e for e in edges if isinstance(e, dict)]),
        task_count=len(tasks),
    )
