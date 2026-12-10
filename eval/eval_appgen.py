"""AppGen environment evaluation.

Evaluates a GUI agent on pre-generated AppGen environments organized by
difficulty level and category.

Expected directory layout:
  <env_dir>/
    min/
      shopping/<app_name>/ui_structure.json
      maps_and_navigation/<app_name>/ui_structure.json
      ...
    mid/
      shopping/<app_name>/ui_structure.json
      ...
    max/
      ...

Each environment has tasks embedded in ui_structure.json. The agent is
evaluated on all tasks in each environment with greedy rollouts.

Metrics:
  - success_rate: fraction of tasks where agent reached target + said complete
  - app_entry_rate: fraction of launcher-start tasks where target app root was reached
  - target_reach_rate: fraction of tasks where target page was reached at least once
  - complete_rate: fraction of tasks where agent emitted complete
  - wrong_complete_rate: fraction of tasks where complete was emitted off target
  - avg_reward: mean trajectory reward (A2B: 1.0 if success, else 0.0)
  - avg_steps: mean number of steps taken per task

Usage:
    python eval/eval_appgen.py \
        --model_path <checkpoint_or_hf_id> \
        --env_dir output/eval_envs

    # Multi-GPU
    python eval/eval_appgen.py \
        --model_path <checkpoint> \
        --env_dir output/eval_envs \
        --num_gpus 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.multiprocessing as mp
from tqdm import tqdm


DIFFICULTY_LEVELS = ["min", "mid", "max"]


# ── Environment loading ──────────────────────────────────────────────

def discover_envs(env_dir: Path) -> list[dict]:
    """Walk the eval env directory and return a list of environment metadata.

    Each entry: {difficulty, category, app_name, ui_path}
    """
    envs = []
    for level in DIFFICULTY_LEVELS:
        level_dir = env_dir / level
        if not level_dir.is_dir():
            continue
        for cat_dir in sorted(level_dir.iterdir()):
            if not cat_dir.is_dir() or cat_dir.name.startswith("_"):
                continue
            for app_dir in sorted(cat_dir.iterdir()):
                if not app_dir.is_dir() or app_dir.name.startswith("."):
                    continue
                ui_path = app_dir / "ui_structure.json"
                if ui_path.exists():
                    envs.append({
                        "difficulty": level,
                        "category": cat_dir.name,
                        "app_name": app_dir.name,
                        "ui_path": str(ui_path),
                    })
    if envs:
        return envs

    # Fallback: no min/mid/max tier layout — recursively find every
    # ui_structure.json under env_dir and treat the whole set as one "mid"
    # tier. Handles flat / arbitrarily-nested eval dirs (e.g. the generated
    # `<category>/<slug>/<app>/ui_structure.json` layout). category is derived
    # from the path component just below env_dir; app_name from the leaf dir.
    for ui_path in sorted(env_dir.rglob("ui_structure.json")):
        app_dir = ui_path.parent
        if app_dir.name.startswith(".") or app_dir.name.startswith("_"):
            continue
        try:
            rel = app_dir.relative_to(env_dir)
            category = rel.parts[0] if rel.parts else app_dir.parent.name
        except ValueError:
            category = app_dir.parent.name
        envs.append({
            "difficulty": "mid",
            "category": category,
            "app_name": app_dir.name,
            "ui_path": str(ui_path),
        })
    return envs


def load_tasks(ui_path: str) -> list[dict]:
    """Load tasks from a ui_structure.json file."""
    from src.sft_data_generator import _to_instruction
    from src.swift_plugin_mobile import _page_graph_distance

    with open(ui_path, "r", encoding="utf-8") as f:
        ui = json.load(f)
    pages = ui.get("pages") or {}
    tasks = ui.get("tasks", [])
    valid = []
    for t in tasks:
        path = t.get("path", []) or []
        if len(path) >= 2:
            # Keep explicit evaluation byte-aligned with UEDBridge._load_tasks:
            # rewritten ``description`` is canonical, while description_orig is
            # retained only as source metadata and must not change the live goal.
            try:
                if _page_graph_distance(pages, path[0], path[-1]) is None:
                    continue
            except Exception:
                # Match the live UED fail-open gate: a broken audit helper must
                # not silently discard an otherwise valid task.
                pass
            raw_desc = t.get("description", "") or t.get("name", "")
            desc = _to_instruction(raw_desc)
            app_entry_pages = sorted(_app_entry_pages(ui, path))
            transitions = list(t.get("transitions") or [])
            valid.append({
                "task_name": t.get("name", ""),
                "task_id": t.get("id", ""),
                "description": desc,
                "start_page": path[0],
                "target_page": path[-1],
                "target_state": (
                    dict(t.get("target_state"))
                    if isinstance(t.get("target_state"), dict)
                    else {}
                ),
                # A path is a page list, while rollout difficulty/GT accuracy is
                # measured in actions. Use the executable transition count.
                "path_length": len(transitions),
                "app_entry_pages": app_entry_pages,
                "app_entry_required": bool(app_entry_pages),
                "transitions": transitions,
            })
    return valid


def _app_entry_pages(ui: dict, path: list[str]) -> set[str]:
    """Pages that count as target-app entry for launcher-start tasks.

    Current launcher envs store the real target app first page in
    app.launcher.app_root_page after semantic ids are resolved. Older/fallback
    envs can still be recognized from the task path: after phone_home/app_drawer
    launcher chrome, the first non-launcher page is the app entry page.
    """
    app = ui.get("app") or {}
    launcher = app.get("launcher") or {}
    pages: set[str] = set()

    app_root = str(launcher.get("app_root_page") or "").strip()
    if app_root:
        pages.add(app_root)

    launcher_pages = {"phone_home", "app_drawer"}
    root_page = str(app.get("root_page") or "").strip()
    starts_from_launcher = (
        bool(launcher)
        or root_page in launcher_pages
        or (bool(path) and path[0] in launcher_pages)
    )
    if starts_from_launcher and not pages:
        for page in path:
            page_id = str(page)
            if page_id not in launcher_pages and not page_id.startswith("ext_app_"):
                pages.add(page_id)
                break

    return pages


def _path_length_bin(path_length: int) -> str:
    if path_length <= 4:
        return "03-04"
    if path_length <= 8:
        return "05-08"
    if path_length <= 12:
        return "09-12"
    if path_length <= 16:
        return "13-16"
    return "17+"


def _check_step_accuracy(agent_action: dict, gt_transition: dict) -> dict:
    """Compare agent action with ground truth transition.

    Returns per-step accuracy breakdown.
    """
    gt_action = gt_transition.get("action", "")
    gt_coord = gt_transition.get("action_coord")
    gt_bbox = gt_transition.get("icon_bbox")

    agent_type = agent_action.get("type", "invalid")

    # The simulator's generated GT uses element semantics (toggle, checkbox,
    # dropdown), while the mobile-use policy emits the physical gesture
    # (tap/click). They are the same executable action for accuracy purposes.
    tap_aliases = {"tap", "click", "toggle", "checkbox", "dropdown"}

    def _semantic_type(action_type: str) -> str:
        normalized = str(action_type or "").strip().lower()
        return "tap" if normalized in tap_aliases else normalized

    semantic_agent_type = _semantic_type(agent_type)
    semantic_gt_action = _semantic_type(gt_action)
    type_correct = semantic_agent_type == semantic_gt_action

    coord_correct = False
    if semantic_agent_type in ("tap", "long_press"):
        if gt_bbox:
            ax, ay = agent_action.get("x", -1), agent_action.get("y", -1)
            x1, y1, x2, y2 = gt_bbox
            coord_correct = (x1 <= ax <= x2) and (y1 <= ay <= y2)
    else:
        # swipe / open_app / press_enter/back/home / type carry no clickable
        # bbox — the action-type match implies the right control was used
        # (mirrors the TRAINING scorer _score_single_step_mobile, which gives
        # coord=1.0 for all non-tap actions). Previously swipe and open_app fell
        # through to coord_correct=False and were ALWAYS scored wrong.
        coord_correct = True

    step_correct = type_correct and coord_correct

    return {
        "type_correct": type_correct,
        "coord_correct": coord_correct,
        "step_correct": step_correct,
        "agent_action": agent_type,
        "gt_action": gt_action,
    }


# ── Single-env evaluation (no model dep at module level) ─────────────

def _task_turn_budget(env, task: dict, global_max_turns: int = 25,
                      turn_slack: int = 10) -> int:
    """Match the live worker's per-task horizon exactly.

    The demonstrated route can be longer than the graph shortest path, so both
    edge counts participate. ``global_max_turns`` is only the no-path fallback,
    as in ``AppGenMultiProcessEnv._budget_for``.
    """
    start_page = task["start_page"]
    target_page = task["target_page"]
    gt_edges = len(task.get("transitions") or [])
    try:
        path = env.get_shortest_path(start_page, target_page)
    except Exception:
        path = None
    if not path or len(path) < 2:
        return max(
            int(global_max_turns),
            gt_edges + int(turn_slack) if gt_edges else 0,
        )
    shortest_edges = len(path) - 1
    return max(shortest_edges, gt_edges) + int(turn_slack)

def evaluate_env(model, env_meta: dict, max_turns: int = 25,
                 greedy: bool = True,
                 coord_space: str = "absolute",
                 turn_slack: int = 10) -> list[dict]:
    """Evaluate a model on all tasks in one environment.

    Returns a list of per-task result dicts with per-step accuracy.
    """
    from src.environment import AppGenEnv, parse_action

    ui_path = env_meta["ui_path"]
    tasks = load_tasks(ui_path)
    if not tasks:
        return []

    env = AppGenEnv(max_turns=max_turns)
    env.load(Path(ui_path))

    results = []
    for task in tasks:
        start_page = task["start_page"]
        target_page = task["target_page"]
        transitions = task["transitions"]
        app_entry_pages = set(task.get("app_entry_pages") or [])
        app_entry_required = bool(task.get("app_entry_required"))
        target_state = task.get("target_state") or None

        # The live GRPO worker mutates this persistent env's horizon before
        # every reset; explicit evaluation must use the same task budget.
        env.max_turns = _task_turn_budget(
            env,
            task,
            global_max_turns=max_turns,
            turn_slack=turn_slack,
        )

        if hasattr(model, "reset"):
            model.reset()  # fresh conversation/history per task

        try:
            desc = task.get("description", "") or task.get("task_name", "")
            obs = env.reset(
                start_page,
                target_page,
                target_state=target_state,
                task_description=desc,
            )
        except Exception:
            results.append({
                **env_meta,
                "task_name": task["task_name"],
                "task_id": task["task_id"],
                "path_length": task["path_length"],
                "success": False,
                "reward": 0.0,
                "num_steps": 0,
                "app_entry_required": app_entry_required,
                "app_entry_pages": sorted(app_entry_pages),
                "app_entry_reached": False,
                "app_entry_step": None,
                "target_reached": False,
                "target_reach_step": None,
                "completed": False,
                "completion_step": None,
                "completion_page": None,
                "complete_on_target": False,
                "wrong_complete": False,
                "target_reached_no_complete": False,
                "target_reached_but_failed": False,
                "final_page": None,
                "truncated": False,
                "step_details": [],
                "step_accuracy": 0.0,
                "type_accuracy": 0.0,
                "coord_accuracy": 0.0,
                "error": "reset_failed",
            })
            continue

        num_steps = 0
        success = False
        reward = 0.0
        step_details = []
        current_page = obs.get("page_id")
        app_entry_reached = bool(app_entry_pages and current_page in app_entry_pages)
        app_entry_step = 0 if app_entry_reached else None
        target_reached = current_page == target_page
        target_reach_step = 0 if target_reached else None
        completed = False
        completion_step = None
        completion_page = None
        complete_on_target = False
        wrong_complete = False
        truncated = False

        while not obs["done"]:
            image_path = obs["image"]
            instruction = obs["instruction"]
            page_before = obs.get("page_id")

            response = model.predict(image_path, instruction, greedy=greedy)

            agent_action = parse_action(response)
            scaled_action = dict(agent_action)
            if coord_space == "normalized":
                sx = env.canvas_w / 1000.0
                sy = env.canvas_h / 1000.0
                for kx, ky in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
                    if kx in scaled_action:
                        scaled_action[kx] = round(scaled_action[kx] * sx)
                    if ky in scaled_action:
                        scaled_action[ky] = round(scaled_action[ky] * sy)

            if num_steps < len(transitions):
                gt = transitions[num_steps]
                step_acc = _check_step_accuracy(scaled_action, gt)
            else:
                step_acc = {
                    "type_correct": False,
                    "coord_correct": False,
                    "step_correct": False,
                    "agent_action": scaled_action.get("type", "invalid"),
                    "gt_action": "n/a",
                }
            issued_complete = scaled_action.get("type") == "complete"
            if issued_complete:
                completed = True
                completion_step = num_steps + 1
                completion_page = page_before
            step_acc["page_before"] = page_before
            step_details.append(step_acc)

            obs, reward, done, info = env.step(response, coord_space=coord_space)
            num_steps += 1
            page_after = obs.get("page_id")
            step_details[-1]["page_after"] = page_after
            step_details[-1]["invalid"] = bool(info.get("invalid"))
            step_details[-1]["navigated_to"] = info.get("navigated_to")
            step_details[-1]["done"] = bool(done)

            if issued_complete:
                # Stateful tasks require both the target page and target-state
                # predicate. The live simulator's verified success is the sole
                # authority; page equality alone over-counts wrong completion.
                complete_on_target = bool(info.get("success", False))
                wrong_complete = not complete_on_target

            if app_entry_pages and page_after in app_entry_pages and not app_entry_reached:
                app_entry_reached = True
                app_entry_step = num_steps
            if page_after == target_page and not target_reached:
                target_reached = True
                target_reach_step = num_steps
            if info.get("truncated"):
                truncated = True

            if done:
                success = info.get("success", False)
                reward = reward
                break

        n_checked = len(step_details)
        step_accuracy = (sum(1 for s in step_details if s["step_correct"])
                         / n_checked if n_checked else 0.0)
        type_accuracy = (sum(1 for s in step_details if s["type_correct"])
                         / n_checked if n_checked else 0.0)
        coord_accuracy = (sum(1 for s in step_details if s["coord_correct"])
                          / n_checked if n_checked else 0.0)

        results.append({
            **env_meta,
            "task_name": task["task_name"],
            "task_id": task["task_id"],
            "path_length": task["path_length"],
            "success": success,
            "reward": reward,
            "num_steps": num_steps,
            "app_entry_required": app_entry_required,
            "app_entry_pages": sorted(app_entry_pages),
            "app_entry_reached": app_entry_reached,
            "app_entry_step": app_entry_step,
            "target_reached": target_reached,
            "target_reach_step": target_reach_step,
            "completed": completed,
            "completion_step": completion_step,
            "completion_page": completion_page,
            "complete_on_target": complete_on_target,
            "wrong_complete": wrong_complete,
            "target_reached_no_complete": target_reached and not completed,
            "target_reached_but_failed": target_reached and not success,
            "final_page": obs.get("page_id"),
            "truncated": truncated,
            "step_accuracy": round(step_accuracy, 4),
            "type_accuracy": round(type_accuracy, 4),
            "coord_accuracy": round(coord_accuracy, 4),
            "step_details": step_details,
        })

    return results


# ── Model wrapper ─────────────────────────────────────────────────────

API_SYSTEM_PROMPT = (
    "You are a GUI navigation agent operating a mobile application. "
    "You can see a screenshot of the current screen (1080x2400 pixels). "
    "Given a navigation goal, output your next action.\n\n"
    "Available actions:\n"
    "  tap(x, y)\n"
    "  long_press(x, y)\n"
    "  type('text')\n"
    "  swipe(x1, y1, x2, y2)\n"
    "  press_enter()\n"
    "  press_back()\n"
    "  press_home()\n"
    "  complete\n\n"
    "Output format:\n"
    "Explain: <brief reasoning>\tAction: <action>\n\n"
    "Coordinates are in absolute pixels (1080x2400), "
    "where (0,0) is top-left and (1080,2400) is bottom-right of the screen. "
    "Use 'complete' when you believe you have reached the target screen."
)

API_MODELS = {"gpt-5", "gpt-4o", "gpt-4.1",
              "gemini-2.5-flash", "gemini-2.5-pro", "gemini-3-flash-preview",
              "claude-sonnet-4-6", "claude-opus-4-6"}


class APIAgent:
    """VLM agent that calls GPT/Gemini/Claude APIs."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._provider = self._detect_provider(model_name)

    @staticmethod
    def _detect_provider(model_name: str) -> str:
        if model_name.startswith("gpt"):
            return "openai"
        elif model_name.startswith("gemini"):
            return "google"
        elif model_name.startswith("claude"):
            return "anthropic"
        raise ValueError(f"Unknown API model: {model_name}")

    def predict(self, image_path: str, instruction: str,
                greedy: bool = False) -> str:
        import base64
        img_b64 = base64.b64encode(
            open(image_path, "rb").read()).decode()

        if self._provider == "openai":
            return self._call_openai(img_b64, instruction)
        elif self._provider == "google":
            return self._call_google(img_b64, instruction)
        elif self._provider == "anthropic":
            return self._call_anthropic(img_b64, instruction)

    def _call_openai(self, img_b64: str, instruction: str) -> str:
        from openai import OpenAI
        client = OpenAI()
        kwargs = {"model": self.model_name,
                  "max_completion_tokens": 2000,
                  "messages": [
                      {"role": "system", "content": API_SYSTEM_PROMPT},
                      {"role": "user", "content": [
                          {"type": "image_url", "image_url": {
                              "url": f"data:image/png;base64,{img_b64}",
                              "detail": "high"}},
                          {"type": "text", "text": instruction},
                      ]}]}
        try:
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""
        except Exception:
            return ""

    def _call_google(self, img_b64: str, instruction: str) -> str:
        from google import genai
        from google.genai import types
        import base64, os
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
        client = genai.Client(api_key=api_key)
        img_bytes = base64.b64decode(img_b64)
        img_part = types.Part.from_bytes(data=img_bytes, mime_type="image/png")
        try:
            resp = client.models.generate_content(
                model=self.model_name,
                contents=[img_part, instruction],
                config=types.GenerateContentConfig(
                    system_instruction=API_SYSTEM_PROMPT,
                    max_output_tokens=500,
                ))
            return resp.text or ""
        except Exception as e:
            print(f"  [Gemini error] {type(e).__name__}: {e}", flush=True)
            return ""

    def _call_anthropic(self, img_b64: str, instruction: str) -> str:
        import anthropic
        from dotenv import load_dotenv
        load_dotenv()
        client = anthropic.Anthropic()
        try:
            resp = client.messages.create(
                model=self.model_name,
                max_tokens=500,
                system=API_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png",
                        "data": img_b64}},
                    {"type": "text", "text": instruction},
                ]}])
            return resp.content[0].text or ""
        except Exception as e:
            print(f"  [Anthropic error] {type(e).__name__}: {e}", flush=True)
            return ""


DEFAULT_MAX_PIXELS = 2629536      # training: train_swift.py --max-pixels 2629536
DEFAULT_MAX_NEW_TOKENS = 512      # must fit <think> + <tool_call>

MOBILE_SYSTEM_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent
    / "prompts" / "system_prompt_qwen25_mobile_abs.txt"
)


def _model_family_from_config(config: dict) -> str:
    """Return the supported Qwen-VL family encoded by a HF config."""
    model_type = str(config.get("model_type") or "").lower()
    architectures = " ".join(
        str(item).lower() for item in (config.get("architectures") or [])
    )
    identity = f"{model_type} {architectures}"
    if "qwen3_vl" in identity or "qwen3vl" in identity:
        return "qwen3_vl"
    if "qwen2_5_vl" in identity or "qwen2.5-vl" in identity:
        return "qwen2_5_vl"
    raise ValueError(
        "Unsupported local model architecture: "
        f"model_type={config.get('model_type')!r} "
        f"architectures={config.get('architectures')!r}"
    )


def _find_checkpoint_args(model_path: str, explicit_path: str | None) -> Path | None:
    """Find the ms-swift args.json associated with a local checkpoint."""
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"SFT args.json not found: {path}")
        return path

    path = Path(model_path).expanduser()
    if not path.exists():
        return None
    current = path if path.is_dir() else path.parent
    for _ in range(8):
        candidate = current / "args.json"
        if candidate.is_file():
            return candidate.resolve()
        if current.parent == current:
            break
        current = current.parent
    return None


def _coord_space_from_system_prompt(prompt: str) -> str:
    """Read the coordinate contract from the exact training prompt."""
    lowered = prompt.lower()
    compact = re.sub(r"\s+", "", lowered)
    # The AMEX/mobile_use prompt expresses the same 0--999 contract as a
    # synthetic 999x999 screen and describes coordinates as pixel offsets,
    # without using the word "normalized".  Preserve the prompt byte-for-byte
    # while interpreting that declared canvas as the evaluator's normalized
    # coordinate space.
    normalized = (
        ("normalized" in lowered and "1000" in lowered)
        or (
            "resolutionis999x999" in compact
            and "pixelsfromtheleftedge" in compact
            and "pixelsfromthetopedge" in compact
        )
    )
    absolute = "absolute" in lowered and "pixel" in lowered
    if normalized == absolute:
        raise ValueError(
            "System prompt must state exactly one coordinate contract: "
            "normalized 0-1000 or absolute pixels"
        )
    return "normalized" if normalized else "absolute"


def _resolve_sft_contract(
    model_path: str,
    model_family: str,
    sft_args_path: str | None = None,
) -> tuple[str, Path, str]:
    """Load the byte-exact SFT prompt and its coordinate contract."""
    exported = Path(model_path) / "appgen_system_prompt.txt"
    if sft_args_path is None and exported.is_file():
        prompt = exported.read_bytes()
        manifest = exported.with_name("appgen_grpo_manifest.json")
        if manifest.is_file():
            identity = json.loads(manifest.read_text(encoding="utf-8"))["system_prompt"]
            if (hashlib.sha256(prompt).hexdigest() != identity["sha256"]
                    or len(prompt) != identity["bytes"]):
                raise ValueError("Exported system prompt does not match its receipt")
        text = prompt.decode("utf-8")
        return text, exported, _coord_space_from_system_prompt(text)
    args_path = _find_checkpoint_args(model_path, sft_args_path)
    if args_path is not None:
        payload = json.loads(args_path.read_text(encoding="utf-8"))
        prompt = payload.get("system")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"missing non-empty system field: {args_path}")
        coord_space = _coord_space_from_system_prompt(prompt)
        return prompt, args_path, coord_space

    if model_family == "qwen2_5_vl":
        prompt = MOBILE_SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
        return prompt, MOBILE_SYSTEM_PROMPT_PATH, "absolute"

    raise FileNotFoundError(
        "Qwen3-VL AppGen evaluation requires the SFT checkpoint args.json "
        "to preserve the exact training prompt. Pass --sft_args_path."
    )


class QwenMobileAgent:
    """Qwen2.5/3-VL agent matching the checkpoint's mobile-use contract.

    Inference contract (mirrors src/swift_plugin_mobile.py training rollouts):
      - system prompt: byte-exact ``system`` value from checkpoint args.json;
        legacy Qwen2.5 checkpoints without args.json retain the absolute-pixel
        repository prompt fallback.
      - coordinate space: inferred from that system prompt and passed through
        to AppGenEnv (Qwen3 SFT uses normalized 0-1000 coordinates).
      - user turn: ``<image> Goal: <task description>``; the conversation
        accumulates across turns but exactly ONE image is attached, on the
        newest user message (earlier user turns keep only the goal text and
        prior assistant turns carry the action history) — same convention as
        ``_append_history_mobile``.
      - assistant output: optional ``<think>...</think>`` then
        ``<tool_call>{"name": "mobile_use", ...}</tool_call>``; history turns
        store the ``_truncate_action`` form exactly like training.
      - generation: greedy for eval, max_new_tokens >= 512,
        max_pixels = 2629536 (min_pixels: processor default, as in training).
    """

    def __init__(self, model_path: str, device: str = "cuda:0",
                 lora_path: str | None = None,
                 max_pixels: int = DEFAULT_MAX_PIXELS,
                 max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                 transcript_format: str | None = None,
                 sft_args_path: str | None = None):
        import torch
        from transformers import AutoConfig, AutoProcessor
        from src.mobile_transcript import normalize_transcript_format

        self._torch = torch
        self.max_pixels = max_pixels
        self.max_new_tokens = max_new_tokens
        self.transcript_format = normalize_transcript_format(
            transcript_format or os.environ.get("APPGEN_TRANSCRIPT_FORMAT")
        )
        config = AutoConfig.from_pretrained(model_path)
        self.model_family = _model_family_from_config(config.to_dict())
        self.system_prompt, self.system_prompt_source, self.coord_space = (
            _resolve_sft_contract(
                model_path, self.model_family, sft_args_path=sft_args_path
            )
        )

        if self.model_family == "qwen3_vl":
            from transformers import Qwen3VLForConditionalGeneration
            model_cls = Qwen3VLForConditionalGeneration
        else:
            from transformers import Qwen2_5_VLForConditionalGeneration
            model_cls = Qwen2_5_VLForConditionalGeneration

        self.model = model_cls.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map={"": device},
        )
        if lora_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model, lora_path).merge_and_unload()
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            model_path, max_pixels=max_pixels)

        prompt_bytes = self.system_prompt.encode("utf-8")
        print(
            "[eval-contract] "
            f"family={self.model_family} coord_space={self.coord_space} "
            f"transcript={self.transcript_format} "
            f"system_source={self.system_prompt_source} "
            f"system_bytes={len(prompt_bytes)} "
            f"system_sha256={hashlib.sha256(prompt_bytes).hexdigest()}",
            flush=True,
        )

        self._messages: list[dict] = []  # episode conversation (no system)

    def reset(self):
        """Clear the episode conversation (call at every task start)."""
        self._messages = []

    def predict(self, image_path: str, instruction: str,
                greedy: bool = True) -> str:
        from qwen_vl_utils import process_vision_info
        from src.swift_plugin_mobile import _truncate_action
        from src.mobile_transcript import (
            INLINE_HISTORY,
            MULTI_TURN,
            NO_HISTORY,
            previous_user_text,
            strip_inline_history,
        )

        # inline_history parity with SFT/live-verl (P4b): the instruction
        # already carries the full "Goal: ... History: ..." state, and the
        # model was trained on a fresh [system, user] chat every step.
        # Accumulating prior turns here would feed an input distribution the
        # model never saw.
        if self.transcript_format == INLINE_HISTORY:
            self._messages = []

        # The env's instruction already carries the full SFT prompt body:
        #   "Goal: <task> History: step1: tap X; step2: swipe up; ..."
        # (label-based inline history, built in AppGenEnv._make_obs). The model
        # was SFT'd on exactly this single-turn string and the GRPO rollout
        # reproduces it per turn, so feed the WHOLE instruction as the user
        # text. (The old code stripped " History: " here, feeding a prompt the
        # model was never trained on -> it could not see its own past actions.)

        if self.transcript_format in (MULTI_TURN, NO_HISTORY):
            instruction = strip_inline_history(instruction)

        # Single-image convention: strip the image from earlier user turns;
        # only the newest user message carries it. For transcript eval, collapse
        # old user turns to the same placeholder used by multi-turn SFT/GRPO.
        for m in self._messages:
            if m["role"] == "user":
                if self.transcript_format == MULTI_TURN:
                    m["content"] = [
                        {"type": "text", "text": previous_user_text()}
                    ]
                else:
                    m["content"] = [c for c in m["content"]
                                    if c.get("type") != "image"]
            elif (m["role"] == "assistant"
                  and os.environ.get("MT_RL_STRIP_PAST_THINK", "1") == "1"):
                for content in m["content"]:
                    if content.get("type") == "text":
                        content["text"] = re.sub(
                            r"<think>.*?</think>\s*",
                            "",
                            content.get("text", ""),
                            flags=re.DOTALL,
                        ).strip()
        # Missing/empty page image (heldout envs keep launcher decoy stub
        # pages with no image for un-mounted ext apps): match the live verl
        # contract (verl_integration/mobilegui/env_manager.py:_load_image),
        # which feeds a black 1092x2408 frame instead of crashing the shard
        # on Image.open('').
        img_for_turn = image_path
        if not image_path or not os.path.isfile(str(image_path)):
            from PIL import Image as _PILImage
            img_for_turn = _PILImage.new("RGB", (1092, 2408))
        self._messages.append({
            "role": "user",
            "content": [
                {"type": "image", "image": img_for_turn,
                 "max_pixels": self.max_pixels},
                {"type": "text", "text": instruction},
            ],
        })

        messages = ([{"role": "system", "content": self.system_prompt}]
                    + self._messages)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=image_inputs, return_tensors="pt"
        ).to(self.model.device)

        gen_kwargs = dict(max_new_tokens=self.max_new_tokens)
        if greedy:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs.update(do_sample=True, temperature=1.0)
        with self._torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)
        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        response = self.processor.tokenizer.decode(
            gen_ids, skip_special_tokens=True).strip()

        # History keeps <think> + first <tool_call> only (training parity).
        self._messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": _truncate_action(response)}],
        })
        return response


def load_model(model_path: str, lora_path: str | None = None,
               device: str = "cuda:0",
               max_pixels: int = DEFAULT_MAX_PIXELS,
               max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
               transcript_format: str | None = None,
               sft_args_path: str | None = None):
    """Load model — API model if recognized, else local QwenMobileAgent."""
    if model_path in API_MODELS or any(
            model_path.startswith(p) for p in ("gpt-", "gemini-", "claude-")):
        return APIAgent(model_path)

    return QwenMobileAgent(
        model_path,
        device=device,
        lora_path=lora_path,
        max_pixels=max_pixels,
        max_new_tokens=max_new_tokens,
        transcript_format=transcript_format,
        sft_args_path=sft_args_path,
    )


def _coord_space_for_model(model) -> str:
    if isinstance(model, APIAgent):
        return "pixel"
    return getattr(model, "coord_space", "absolute")


# ── Multi-GPU worker ──────────────────────────────────────────────────

def _worker(gpu_id: int, model_path: str, lora_path: str | None,
            env_chunk: list[dict], max_turns: int, result_queue,
            max_pixels: int = DEFAULT_MAX_PIXELS,
            max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
            transcript_format: str | None = None,
            sft_args_path: str | None = None):
    """Worker process for multi-GPU evaluation."""
    device = f"cuda:{gpu_id}"
    model = load_model(model_path, lora_path, device,
                       max_pixels=max_pixels, max_new_tokens=max_new_tokens,
                       transcript_format=transcript_format,
                       sft_args_path=sft_args_path)
    cs = _coord_space_for_model(model)

    for env_meta in env_chunk:
        label = f"{env_meta['difficulty']}/{env_meta['category']}"
        results = evaluate_env(model, env_meta, max_turns=max_turns,
                               coord_space=cs)
        for r in results:
            result_queue.put(r)
        n_ok = sum(1 for r in results if r["success"])
        print(f"  [GPU{gpu_id}] {label}/{env_meta['app_name']}: "
              f"{n_ok}/{len(results)} tasks succeeded")


# ── Reporting ─────────────────────────────────────────────────────────

def aggregate_results(results: list[dict]) -> dict:
    """Aggregate per-task results into summary tables."""
    by_diff = defaultdict(list)
    by_cat = defaultdict(list)
    by_diff_cat = defaultdict(list)
    by_path_bin = defaultdict(list)

    for r in results:
        by_diff[r["difficulty"]].append(r)
        by_cat[r["category"]].append(r)
        by_diff_cat[(r["difficulty"], r["category"])].append(r)
        by_path_bin[_path_length_bin(int(r.get("path_length", 0) or 0))].append(r)

    def _stats(items):
        n = len(items)
        if n == 0:
            return {"success_rate": 0.0, "avg_reward": 0.0, "avg_steps": 0.0,
                    "step_accuracy": 0.0, "type_accuracy": 0.0,
                    "coord_accuracy": 0.0, "app_entry_rate": 0.0,
                    "target_reach_rate": 0.0, "complete_rate": 0.0,
                    "complete_on_target_rate": 0.0, "wrong_complete_rate": 0.0,
                    "target_reached_no_complete_rate": 0.0,
                    "target_reached_but_failed_rate": 0.0,
                    "timeout_rate": 0.0,
                    "total_tasks": 0}
        successes = sum(1 for i in items if i["success"])
        app_entry_items = [i for i in items if i.get("app_entry_required")]
        app_entry_reached = sum(1 for i in app_entry_items if i.get("app_entry_reached"))
        target_reached = sum(1 for i in items if i.get("target_reached"))
        completed = sum(1 for i in items if i.get("completed"))
        complete_on_target = sum(1 for i in items if i.get("complete_on_target"))
        wrong_complete = sum(1 for i in items if i.get("wrong_complete"))
        target_reached_no_complete = sum(
            1 for i in items if i.get("target_reached_no_complete")
        )
        target_reached_but_failed = sum(
            1 for i in items if i.get("target_reached_but_failed")
        )
        timeouts = sum(1 for i in items if i.get("truncated"))

        target_steps = [
            i.get("target_reach_step") for i in items
            if i.get("target_reach_step") is not None
        ]
        completion_steps = [
            i.get("completion_step") for i in items
            if i.get("completion_step") is not None
        ]
        return {
            "success_rate": successes / n,
            "avg_reward": sum(i["reward"] for i in items) / n,
            "avg_steps": sum(i["num_steps"] for i in items) / n,
            "step_accuracy": sum(i.get("step_accuracy", 0) for i in items) / n,
            "type_accuracy": sum(i.get("type_accuracy", 0) for i in items) / n,
            "coord_accuracy": sum(i.get("coord_accuracy", 0) for i in items) / n,
            "app_entry_rate": (
                app_entry_reached / len(app_entry_items) if app_entry_items else 0.0
            ),
            "target_reach_rate": target_reached / n,
            "complete_rate": completed / n,
            "complete_on_target_rate": complete_on_target / n,
            "wrong_complete_rate": wrong_complete / n,
            "target_reached_no_complete_rate": target_reached_no_complete / n,
            "target_reached_but_failed_rate": target_reached_but_failed / n,
            "timeout_rate": timeouts / n,
            "avg_target_reach_step": (
                sum(target_steps) / len(target_steps) if target_steps else 0.0
            ),
            "avg_completion_step": (
                sum(completion_steps) / len(completion_steps)
                if completion_steps else 0.0
            ),
            "total_tasks": n,
            "successes": successes,
            "app_entry_tasks": len(app_entry_items),
            "app_entry_reached": app_entry_reached,
            "target_reached": target_reached,
            "completed": completed,
            "complete_on_target": complete_on_target,
            "wrong_complete": wrong_complete,
            "target_reached_no_complete": target_reached_no_complete,
            "target_reached_but_failed": target_reached_but_failed,
            "timeouts": timeouts,
        }

    summary = {
        "overall": _stats(results),
        "by_difficulty": {d: _stats(rs) for d, rs in sorted(by_diff.items())},
        "by_category": {c: _stats(rs) for c, rs in sorted(by_cat.items())},
        "by_path_length": {
            b: _stats(rs) for b, rs in sorted(by_path_bin.items())
        },
        "by_difficulty_category": {
            f"{d}/{c}": _stats(rs)
            for (d, c), rs in sorted(by_diff_cat.items())
        },
    }
    return summary


def print_results(summary: dict):
    """Print results in a readable table format."""
    def _entry_fmt(s: dict) -> str:
        if s.get("app_entry_tasks", 0) <= 0:
            return "n/a"
        return f"{s['app_entry_rate']:.1%}"

    print()
    print("=" * 75)
    print("AppGen Eval Results")
    print("=" * 75)

    # Overall
    o = summary["overall"]
    print(f"\nOverall: success={o['success_rate']:.1%} "
          f"({o.get('successes', 0)}/{o['total_tasks']}) "
          f"avg_reward={o['avg_reward']:.3f} "
          f"avg_steps={o['avg_steps']:.1f}")
    print(f"  step_accuracy={o['step_accuracy']:.1%} "
          f"type_accuracy={o['type_accuracy']:.1%} "
          f"coord_accuracy={o['coord_accuracy']:.1%}")
    print(f"  app_entry={_entry_fmt(o)} "
          f"({o.get('app_entry_reached', 0)}/{o.get('app_entry_tasks', 0)}) "
          f"target_reach={o['target_reach_rate']:.1%} "
          f"({o.get('target_reached', 0)}/{o['total_tasks']}) "
          f"complete={o['complete_rate']:.1%} "
          f"wrong_complete={o['wrong_complete_rate']:.1%} "
          f"reach_no_complete={o['target_reached_no_complete_rate']:.1%} "
          f"timeout={o['timeout_rate']:.1%}")

    # By difficulty
    print(f"\n{'Difficulty':<12} {'Success':>10} {'Entry':>10} {'Target':>10} "
          f"{'Complete':>10} {'WrongC':>10} {'ReachNoC':>10} {'Steps':>8} {'Tasks':>8}")
    print("-" * 100)
    for level in DIFFICULTY_LEVELS:
        if level in summary["by_difficulty"]:
            s = summary["by_difficulty"][level]
            print(f"{level:<12} {s['success_rate']:>9.1%} "
                  f"{_entry_fmt(s):>10} {s['target_reach_rate']:>9.1%} "
                  f"{s['complete_rate']:>9.1%} {s['wrong_complete_rate']:>9.1%} "
                  f"{s['target_reached_no_complete_rate']:>9.1%} "
                  f"{s['avg_steps']:>8.1f} {s['total_tasks']:>8}")

    # By category
    print(f"\n{'Category':<25} {'Success':>10} {'Entry':>10} {'Target':>10} "
          f"{'Complete':>10} {'WrongC':>10} {'ReachNoC':>10} {'Tasks':>8}")
    print("-" * 100)
    for cat, s in sorted(summary["by_category"].items()):
        print(f"{cat:<25} {s['success_rate']:>9.1%} "
              f"{_entry_fmt(s):>10} {s['target_reach_rate']:>9.1%} "
              f"{s['complete_rate']:>9.1%} {s['wrong_complete_rate']:>9.1%} "
              f"{s['target_reached_no_complete_rate']:>9.1%} "
              f"{s['total_tasks']:>8}")

    # By path length
    print(f"\n{'PathLen':<12} {'Success':>10} {'Entry':>10} {'Target':>10} "
          f"{'Complete':>10} {'WrongC':>10} {'ReachNoC':>10} {'Tasks':>8}")
    print("-" * 90)
    for bin_name, s in sorted(summary["by_path_length"].items()):
        print(f"{bin_name:<12} {s['success_rate']:>9.1%} "
              f"{_entry_fmt(s):>10} {s['target_reach_rate']:>9.1%} "
              f"{s['complete_rate']:>9.1%} {s['wrong_complete_rate']:>9.1%} "
              f"{s['target_reached_no_complete_rate']:>9.1%} "
              f"{s['total_tasks']:>8}")

    # Cross-table: difficulty × category (success rate)
    categories = sorted(summary["by_category"].keys())
    print(f"\n  Success Rate by Difficulty x Category:")
    print(f"{'':>25}", end="")
    for level in DIFFICULTY_LEVELS:
        print(f" {level:>8}", end="")
    print()
    print("-" * (25 + 9 * len(DIFFICULTY_LEVELS)))
    for cat in categories:
        print(f"{cat:<25}", end="")
        for level in DIFFICULTY_LEVELS:
            key = f"{level}/{cat}"
            if key in summary["by_difficulty_category"]:
                s = summary["by_difficulty_category"][key]
                print(f" {s['success_rate']:>7.0%}", end="")
            else:
                print(f" {'—':>8}", end="")
        print()

    # Cross-table: difficulty × category (step accuracy)
    print(f"\n  Step Accuracy by Difficulty x Category:")
    print(f"{'':>25}", end="")
    for level in DIFFICULTY_LEVELS:
        print(f" {level:>8}", end="")
    print()
    print("-" * (25 + 9 * len(DIFFICULTY_LEVELS)))
    for cat in categories:
        print(f"{cat:<25}", end="")
        for level in DIFFICULTY_LEVELS:
            key = f"{level}/{cat}"
            if key in summary["by_difficulty_category"]:
                s = summary["by_difficulty_category"][key]
                print(f" {s['step_accuracy']:>7.0%}", end="")
            else:
                print(f" {'—':>8}", end="")
        print()


# ── Main ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate GUI agent on pre-generated AppGen environments")
    parser.add_argument("--model_path", required=True,
                        help="Model checkpoint or HuggingFace model ID")
    parser.add_argument("--lora_path", default=None,
                        help="Optional LoRA adapter path")
    parser.add_argument("--env_dir", type=Path, required=True,
                        help="Root of eval environments (contains min/mid/max)")
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--max_turns", type=int, default=25,
                        help="Max steps per task episode "
                             "(training MT_RL_MAX_TURNS=25)")
    parser.add_argument("--max_pixels", type=int, default=DEFAULT_MAX_PIXELS,
                        help="Vision max_pixels (must match training)")
    parser.add_argument("--max_new_tokens", type=int,
                        default=DEFAULT_MAX_NEW_TOKENS,
                        help="Generation budget (>=512 for <think>+tool_call)")
    parser.add_argument("--transcript_format",
                        choices=["inline_history", "no_history", "multi_turn"],
                        default=os.environ.get("APPGEN_TRANSCRIPT_FORMAT", "inline_history"),
                        help="Prompt/history format for local Qwen eval")
    parser.add_argument(
        "--sft_args_path",
        default=None,
        help=("Path to the checkpoint args.json containing the exact SFT "
              "system prompt; required for Qwen3 if it is not under model_path"),
    )
    parser.add_argument(
        "--launcher_registry",
        default=os.environ.get("LAUNCHER_REGISTRY"),
        help=("Optional launcher registry used to resolve empty/stale external "
              "app paths in portable evaluation pools"),
    )
    parser.add_argument(
        "--launcher_source_roots",
        default=os.environ.get("LAUNCHER_SOURCE_ROOTS"),
        help=("Optional os.pathsep-separated environment roots used as a "
              "unique-alias fallback for legacy external app paths"),
    )
    parser.add_argument("--output_file", default=None,
                        help="Save results JSON to this path")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.launcher_registry:
        # AppGenEnv resolves legacy cross-app aliases during load.  Set this
        # before multi-GPU workers are spawned so every evaluator inherits the
        # same deterministic registry snapshot.
        os.environ["LAUNCHER_REGISTRY"] = str(args.launcher_registry)
    if args.launcher_source_roots:
        os.environ["LAUNCHER_SOURCE_ROOTS"] = str(args.launcher_source_roots)

    # Discover environments
    envs = discover_envs(args.env_dir)
    if not envs:
        print(f"[ERROR] No environments found in {args.env_dir}")
        print("Expected layout: <env_dir>/{min,mid,max}/<category>/<app>/ui_structure.json")
        sys.exit(1)

    # Count summary
    diff_counts = defaultdict(int)
    cat_counts = defaultdict(int)
    for e in envs:
        diff_counts[e["difficulty"]] += 1
        cat_counts[e["category"]] += 1

    print("=" * 60)
    print("AppGen Environment Evaluation")
    print("=" * 60)
    print(f"  Model:       {args.model_path}")
    print(f"  Env dir:     {args.env_dir}")
    print(f"  Environments: {len(envs)}")
    for level in DIFFICULTY_LEVELS:
        print(f"    {level}: {diff_counts.get(level, 0)}")
    print(f"  Categories:  {len(cat_counts)}")
    print(f"  GPUs:        {args.num_gpus}")
    print(f"  Max turns:   {args.max_turns}")
    if args.launcher_registry:
        print(f"  Launcher registry: {args.launcher_registry}")
    if args.launcher_source_roots:
        print(f"  Launcher source roots: {args.launcher_source_roots}")
    print()

    t0 = time.time()

    all_results = []

    if args.num_gpus > 1:
        mp.set_start_method("spawn", force=True)
        result_queue = mp.Queue()

        chunk_size = (len(envs) + args.num_gpus - 1) // args.num_gpus
        processes = []
        for gpu_id in range(args.num_gpus):
            start = gpu_id * chunk_size
            end = min(start + chunk_size, len(envs))
            if start >= end:
                continue
            chunk = envs[start:end]
            p = mp.Process(
                target=_worker,
                args=(gpu_id, args.model_path, args.lora_path,
                      chunk, args.max_turns, result_queue,
                      args.max_pixels, args.max_new_tokens,
                      args.transcript_format, args.sft_args_path),
            )
            p.start()
            processes.append(p)

        # Drain WHILE workers run: joining first deadlocks once a worker's
        # queued results exceed the OS pipe buffer (multiprocessing docs,
        # "joining processes that use queues"), and a crashed worker
        # previously vanished silently -> a num_tasks=0 stub result file.
        import queue as _queue
        while True:
            try:
                all_results.append(result_queue.get(timeout=1.0))
            except _queue.Empty:
                if all(not p.is_alive() for p in processes):
                    break
        while True:  # flush anything raced in after the last get
            try:
                all_results.append(result_queue.get_nowait())
            except _queue.Empty:
                break
        for p in processes:
            p.join()
        bad = {p.pid: p.exitcode for p in processes
               if p.exitcode not in (0, None)}
        if bad:
            print(f"[ERROR] eval worker(s) died: {bad}; only "
                  f"{len(all_results)} task results collected")
            sys.exit(1)
    else:
        model = load_model(args.model_path, args.lora_path, "cuda:0",
                           max_pixels=args.max_pixels,
                           max_new_tokens=args.max_new_tokens,
                           transcript_format=args.transcript_format,
                           sft_args_path=args.sft_args_path)
        cs = _coord_space_for_model(model)
        for env_meta in tqdm(envs, desc="Evaluating"):
            results = evaluate_env(model, env_meta, max_turns=args.max_turns,
                                   coord_space=cs)
            all_results.extend(results)
            if args.verbose:
                n_ok = sum(1 for r in results if r["success"])
                label = f"{env_meta['difficulty']}/{env_meta['category']}"
                print(f"  {label}/{env_meta['app_name']}: "
                      f"{n_ok}/{len(results)} tasks succeeded")

    elapsed = time.time() - t0

    if not all_results:
        print("[ERROR] zero task results collected; refusing to write an "
              "empty (stub) result file")
        sys.exit(1)

    # Aggregate and print
    summary = aggregate_results(all_results)
    print_results(summary)
    print(f"\nTotal time: {elapsed:.1f}s")

    # Save
    if args.output_file:
        output = {
            "model_path": args.model_path,
            "env_dir": str(args.env_dir),
            "num_envs": len(envs),
            "num_tasks": len(all_results),
            "sft_args_path": args.sft_args_path,
            "transcript_format": args.transcript_format,
            "elapsed_sec": round(elapsed, 1),
            "summary": summary,
            "per_task": all_results,
        }
        os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"Results saved to {args.output_file}")


if __name__ == "__main__":
    main()
