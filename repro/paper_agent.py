"""Run Android benchmarks with the checkpoint adapter recovered from paper runs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def verify_sources():
    for record in json.loads((ROOT / 'category_source.lock.json').read_text()):
        path = ROOT / record['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('Archived category source changed: ' + record['path'])


def make_agent(env, args):
    from PIL import Image
    from android_world.env import actuation, json_action
    from qwen3vl.adapters.android_world import AndroidWorldQwen3VLAgent
    from repro.android import CheckedAdbController, json_safe
    from repro.serve import MODEL_ID, MODEL_REVISION, verified_prompt

    os.environ['AW_PINNED_MODEL_SNAPSHOT'] = args.model_path
    if (ROOT / 'exact_system_prompt.txt').read_text() != verified_prompt(Path(args.model_path)):
        raise ValueError('Archived prompt differs from the checkpoint')

    class CheckedEnvironment:
        def __init__(self):
            self.controller = CheckedAdbController(env.controller)

        def __getattr__(self, name):
            return getattr(env, name)

        @property
        def interaction_cache(self):
            return env.interaction_cache

        @interaction_cache.setter
        def interaction_cache(self, value):
            # Task setup resets this through the wrapper, while ANSWER actions
            # write through the underlying AsyncAndroidEnv. Both must address
            # the same value or information-retrieval validators always see ''.
            env.interaction_cache = value

        def execute_action(self, action):
            if action.action_type in (json_action.ANSWER, json_action.STATUS):
                return env.execute_action(action)
            state = env.get_state(wait_to_stabilize=False)
            return actuation.execute_adb_action(action, state.ui_elements,
                                                 env.logical_screen_size, self.controller)

    class RecordedAgent(AndroidWorldQwen3VLAgent):
        episode = 0

        def reset(self, go_home=False):
            super().reset(go_home)
            self.episode += 1

        def step(self, goal):
            result = super().step(goal)
            record = {key: value for key, value in result.data.items() if key != 'screenshot'}
            record.update(goal=goal, episode=self.episode, action_index=len(self.history))
            pixels = result.data.get('screenshot')
            if args.save_screenshots and pixels is not None:
                path = Path(args.output_dir) / 'screenshots' / f'{self.episode:03d}_{len(self.history):03d}.png'
                path.parent.mkdir(exist_ok=True)
                Image.fromarray(pixels).save(path)
                record['screenshot'] = str(path)
            with (Path(args.output_dir) / 'steps.jsonl').open('a') as stream:
                stream.write(json.dumps(json_safe(record), default=str) + '\n')
            return result

    return RecordedAgent(
        CheckedEnvironment(), model_name=MODEL_ID, model_revision=MODEL_REVISION,
        device=args.device, torch_dtype='bfloat16', max_new_tokens=4096,
        mode='local', save_failed_tasks=False,
    )


def main():
    verify_sources()
    sys.path.insert(0, str(ROOT / 'paper_runtime'))
    from repro.android import main as run
    run()


if __name__ == '__main__':
    main()
