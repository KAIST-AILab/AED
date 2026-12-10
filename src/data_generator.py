"""Convert AppGen ui_structure.json into training data.

All coordinates are raw pixel values from the device resolution.

Generates three datasets:
  1. SFT:    supervised (screenshot, goal, action) for all paths
  2. ST-RL:  single-turn RL (predict next action given goal)
  3. MT-RL:  multi-turn RL (navigate from A to B)

Action format (AMEX-compatible):
  "Explain: tap element.\tAction: tap(start_box='<|box_start|>(540,1200)<|box_end|>')"
"""
from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any

from .environment import AppGenEnv, bbox_center, format_tap_action, format_complete_action




class DataGenerator:
    """Generates training data from a loaded AppGenEnv."""

    def __init__(self, env: AppGenEnv):
        self.env = env

    def generate_sft_data(
        self,
        max_path_length: int = 8,
        include_complete: bool = True,
    ) -> list[dict[str, Any]]:
        """Generate SFT data in AMEX format."""
        pages = self.env.get_all_page_ids()
        samples = []
        idx = 0

        for start, end in itertools.permutations(pages, 2):
            path_actions = self.env.get_path_with_actions(start, end)
            if path_actions is None or len(path_actions) > max_path_length:
                continue

            path_pages = self.env.get_shortest_path(start, end)
            task_desc = (
                f"Navigate from {self._get_page_name(start)} "
                f"to {self._get_page_name(end)}"
            )

            for step_idx, (page_id, action_elem, bbox) in enumerate(path_actions):
                cx, cy = bbox_center(bbox)
                elem_label = self._get_element_label(page_id, action_elem)
                action_text = format_tap_action(f"tap {elem_label}", cx, cy)
                image_path = self.env.get_page_image_path(page_id)

                samples.append({
                    "action_type": "TAP",
                    "idx": idx,
                    "images": [image_path] if image_path else [],
                    "messages": [
                        {"role": "user", "content": f"<image> Goal: {task_desc}"},
                        {"role": "assistant", "content": action_text},
                    ],
                    "source": "appgen_sft",
                    "task": task_desc,
                    "path_length": len(path_actions),
                    "step": step_idx,
                    "start_page": start,
                    "end_page": end,
                    "current_page": page_id,
                    "bbox": bbox,
                })
                idx += 1

            if include_complete and path_pages and len(path_pages) > 1:
                final_page = path_pages[-1]
                image_path = self.env.get_page_image_path(final_page)

                samples.append({
                    "action_type": "TASK_COMPLETE",
                    "idx": idx,
                    "images": [image_path] if image_path else [],
                    "messages": [
                        {"role": "user", "content": f"<image> Goal: {task_desc}"},
                        {"role": "assistant", "content": format_complete_action()},
                    ],
                    "source": "appgen_sft",
                    "task": task_desc,
                    "path_length": len(path_actions),
                    "step": len(path_actions),
                    "start_page": start,
                    "end_page": end,
                    "current_page": final_page,
                    "bbox": [],
                })
                idx += 1

        return samples

    def generate_st_rl_data(
        self,
        max_path_length: int = 8,
        target_samples: int | None = None,
    ) -> list[dict[str, Any]]:
        """Generate single-turn RL data in AMEX format."""
        pages = self.env.get_all_page_ids()
        samples = []
        idx = 0

        all_pairs = list(itertools.permutations(pages, 2))
        random.shuffle(all_pairs)

        for start, end in all_pairs:
            path_actions = self.env.get_path_with_actions(start, end)
            if path_actions is None or len(path_actions) > max_path_length:
                continue

            task_desc = (
                f"Navigate from {self._get_page_name(start)} "
                f"to {self._get_page_name(end)}"
            )

            for step_idx, (page_id, action_elem, bbox) in enumerate(path_actions):
                cx, cy = bbox_center(bbox)
                elem_label = self._get_element_label(page_id, action_elem)
                action_text = format_tap_action(f"tap {elem_label}", cx, cy)
                image_path = self.env.get_page_image_path(page_id)

                samples.append({
                    "action_type": "TAP",
                    "idx": idx,
                    "images": [image_path] if image_path else [],
                    "messages": [
                        {"role": "user", "content": f"<image> Goal: {task_desc}"},
                        {"role": "assistant", "content": action_text},
                    ],
                    "source": "appgen_st_rl",
                    "task": task_desc,
                    "path_length": len(path_actions),
                    "step": step_idx,
                    "start_page": start,
                    "end_page": end,
                    "current_page": page_id,
                    "bbox": bbox,
                })
                idx += 1

            if target_samples and len(samples) >= target_samples:
                break

        if target_samples:
            samples = samples[:target_samples]
        random.shuffle(samples)
        return samples

    def generate_mt_rl_data(
        self,
        max_path_length: int = 8,
        max_tasks: int | None = None,
    ) -> list[dict[str, Any]]:
        """Generate multi-turn RL data in AMEX format."""
        pages = self.env.get_all_page_ids()
        samples = []
        idx = 0

        all_pairs = list(itertools.permutations(pages, 2))
        random.shuffle(all_pairs)

        for start, end in all_pairs:
            path = self.env.get_shortest_path(start, end)
            if path is None or len(path) - 1 > max_path_length:
                continue

            path_actions = self.env.get_path_with_actions(start, end)
            if not path_actions:
                continue

            page_id, action_elem, bbox = path_actions[0]
            cx, cy = bbox_center(bbox)
            elem_label = self._get_element_label(page_id, action_elem)
            action_text = format_tap_action(f"tap {elem_label}", cx, cy)
            image_path = self.env.get_page_image_path(start)

            task_desc = (
                f"Navigate from {self._get_page_name(start)} "
                f"to {self._get_page_name(end)}"
            )

            samples.append({
                "action_type": "TAP",
                "idx": idx,
                "images": [image_path] if image_path else [],
                "messages": [
                    {"role": "user", "content": f"<image> Goal: {task_desc}"},
                    {"role": "assistant", "content": action_text},
                ],
                "source": "appgen_mt_rl",
                "task": task_desc,
                "path_length": len(path) - 1,
                "start_page": start,
                "end_page": end,
                "current_page": start,
                "target_page": end,
                "bbox": bbox,
            })
            idx += 1

            if max_tasks and len(samples) >= max_tasks:
                break

        random.shuffle(samples)
        return samples

    def _get_page_name(self, page_id: str) -> str:
        pdata = self.env._pages.get(page_id, {})
        name = pdata.get("page_name", "")
        if name:
            return name
        sem = pdata.get("semantic_id", "")
        if sem:
            return sem.replace("_", " ").title()
        return page_id

    def _get_element_label(self, page_id: str, element_id: str) -> str:
        pdata = self.env._pages.get(page_id, {})
        for t in pdata.get("transitions", []):
            if t.get("target_element") == element_id:
                return element_id.replace("_", " ")
        return element_id.replace("_", " ")


def generate_dataset_from_apps(
    ui_structure_paths: list[str | Path],
    output_dir: str | Path,
    sft_max_path: int = 8,
    st_rl_target: int | None = None,
    mt_rl_max_tasks: int | None = None,
):
    """Generate combined datasets from multiple apps."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_sft, all_st_rl, all_mt_rl = [], [], []

    for ui_path in ui_structure_paths:
        ui_path = Path(ui_path)
        if not ui_path.exists():
            print(f"[datagen] skipping missing {ui_path}")
            continue

        env = AppGenEnv()
        env.load(ui_path)
        gen = DataGenerator(env)

        app_id = env._ui.get("app", {}).get("application_id", ui_path.parent.name)
        print(f"[datagen] {app_id} ({len(env.get_all_page_ids())} pages)")

        sft = gen.generate_sft_data(max_path_length=sft_max_path)
        st_rl = gen.generate_st_rl_data(max_path_length=sft_max_path, target_samples=st_rl_target)
        mt_rl = gen.generate_mt_rl_data(max_path_length=sft_max_path, max_tasks=mt_rl_max_tasks)

        for s in sft + st_rl + mt_rl:
            s["app_id"] = app_id

        all_sft.extend(sft)
        all_st_rl.extend(st_rl)
        all_mt_rl.extend(mt_rl)
        print(f"  SFT={len(sft)}, ST-RL={len(st_rl)}, MT-RL={len(mt_rl)}")

    for lst in (all_sft, all_st_rl, all_mt_rl):
        random.shuffle(lst)
        for i, s in enumerate(lst):
            s["idx"] = i

    sft_path = out / "sft_data.json"
    st_rl_path = out / "st_rl_data.json"
    mt_rl_path = out / "mt_rl_data.json"

    for path, data in [(sft_path, all_sft), (st_rl_path, all_st_rl), (mt_rl_path, all_mt_rl)]:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[datagen] total: SFT={len(all_sft)}, ST-RL={len(all_st_rl)}, MT-RL={len(all_mt_rl)}")
    return {"sft": str(sft_path), "st_rl": str(st_rl_path), "mt_rl": str(mt_rl_path)}
