"""Patch an installed verl-agent (langfengQ/verl-agent @ 20bd331) to add the
AppGen mobile-GUI (``mobilegui``) env + UED (PLR/ACCEL) wiring.

Mirrors the style of ``scripts/patch_grpo_vllm.py``: read source file ->
exact string-replace -> write back, every patch idempotent, each prints what it
did (or a clear skip message if the anchor string is absent). NO in-place edits
to the verl-agent checkout at author time — the Docker image clones
verl-agent@20bd331, drops our ``verl_integration`` package on PYTHONPATH, then
runs this script to splice three call-sites into the installed tree.

The three target files + the EXACT anchor strings matched (verified against
/private/tmp/verl-agent-src @20bd331):

(1) agent_system/environments/env_manager.py  ::  make_envs (:602)
    Anchor = the final ``else:`` dispatch arm (env_manager.py:697-699):
        ``    else:\n        print("Environment not supported")\n        exit(1)``
    We insert an ``elif "mobilegui"/"appgen" in env_name`` arm BEFORE it that
    builds ``build_appgen_envs`` (train group_n=env.rollout.n, val group_n=1)
    + ``AppGenEnvironmentManager`` exactly like the ``search`` arm
    (env_manager.py:612-620), and forwards kwargs the way
    SearchEnvironmentManager.reset does (env_manager.py:53-54).

(2) verl/trainer/ppo/ray_trainer.py  ::  RayPPOTrainer.__init__ + fit()
    (2a) Construct the UED bridge in __init__ right after envs are stored:
         Anchor (ray_trainer.py:419-421):
             ``        self.envs = envs\n        self.val_envs = val_envs\n``
             ``        self.traj_collector = traj_collector``
    (2b) Inject per-row env_kwargs onto gen_batch immediately BEFORE the
         agent-environment loop. Anchor (ray_trainer.py:1081-1087):
             ``                        ################ agent-environment loop ###############\n``
             ``                        gen_batch_output = self.traj_collector.multi_turn_loop(``
         The env_kwargs channel is popped at ray_trainer.py:1062-1067 onto
         gen_batch and consumed at rollout_loop.py:309
         ``envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))``.
    (2c) Report regret to the UED teacher + apply PLR-perp masking right AFTER
         compute_advantage. Anchor (ray_trainer.py:1221-1236): the
         ``batch = compute_advantage(`` ... ``)`` call, matched by its tail
         ``                            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,\n``
         ``                        )``.

(3) agent_system/multi_turn_rollout/rollout_loop.py  ::  vanilla_multi_turn_loop
    Re-attach env_id + score_only onto the per-step batch.non_tensor_batch
    alongside uid/traj_uid so they survive to_list_of_dict (:391) ->
    gather_rollout_data collate (:281) -> the ``batch = gen_batch_output`` swap
    (ray_trainer.py:1108-1109). Anchors:
      - capture at the reset/pop site (rollout_loop.py:309):
            ``        obs, infos = envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))``
      - attach at the uid/traj_uid site (rollout_loop.py:358-359):
            ``            batch.non_tensor_batch['uid'] = uid_batch\n``
            ``            batch.non_tensor_batch['traj_uid'] = traj_uid``

env_kwargs SCHEMA (our design, one dict per dataset row == one UED task row ==
one uid-group of env.rollout.n trajectories):
    {env_id, task_id, ued_category, ued_warmup, ued_task_length,
     ui_structure_path, start_page, target_page, target_state,
     task_description, mode, score_only, ued_pad}
score_only == (plr_perp and mode not in {"replay", "simple"}); PLR-perp gives
gradient only to replay rows, while simple_path and non-PLR arms train directly.
All modes still compute advantages for the regret signal.
ued_pad rows only fill verl's fixed batch width and are masked out of both UED
reporting and actor loss.

The UEDBridge / AppGenEnvironmentManager / build_appgen_envs / appgen_projection
live in our package (other integration files):
    verl_integration.mobilegui.{envs,env_manager,projection,ued_bridge}
This script only splices the call-sites; it never reimplements them.
"""

from __future__ import annotations

import importlib.util
import pathlib


# ── locate the installed verl-agent tree ──────────────────────────────────
# verl-agent is not a pip package; it is run from its repo root (the Docker
# image clones it and adds the root to sys.path). We resolve files relative to
# the importable ``agent_system`` package, matching how the image lays it out.
def _pkg_dir(modname: str) -> pathlib.Path | None:
    source_dir = pathlib.Path(__file__).resolve().parents[1].joinpath(*modname.split("."))
    if source_dir.is_dir():
        return source_dir
    spec = importlib.util.find_spec(modname)
    if spec is None:
        return None
    # package __init__ -> parent dir; namespace pkg -> first search location.
    if spec.origin and spec.origin != "namespace":
        return pathlib.Path(spec.origin).parent
    if spec.submodule_search_locations:
        return pathlib.Path(list(spec.submodule_search_locations)[0])
    return None


def _apply(path: pathlib.Path, old: str, new: str, sentinel: str, label: str) -> None:
    """Idempotent exact string-replace with clear logging (patch_grpo_vllm style)."""
    if not path.exists():
        print(f"[patch_verl_agent] {label}: target file absent ({path}); skipping")
        return
    src = path.read_text()
    if sentinel in src:
        print(f"[patch_verl_agent] {label}: already patched")
        return
    if old not in src:
        print(f"[patch_verl_agent] {label}: anchor string NOT found in {path.name}; "
              "skipping (verl-agent layout changed — re-verify against @20bd331)")
        return
    path.write_text(src.replace(old, new, 1))
    print(f"[patch_verl_agent] {label}: patched {path}")


agent_env_dir = _pkg_dir("agent_system.environments")
verl_ppo_dir = _pkg_dir("verl.trainer.ppo")
verl_utils_dir = _pkg_dir("verl.utils")
mt_rollout_dir = _pkg_dir("agent_system.multi_turn_rollout")
gigpo_dir = _pkg_dir("gigpo")
verl_vllm_rollout_dir = _pkg_dir("verl.workers.rollout.vllm_rollout")
verl_actor_dir = _pkg_dir("verl.workers.actor")

if (agent_env_dir is None or verl_ppo_dir is None or
        verl_utils_dir is None or mt_rollout_dir is None or gigpo_dir is None or
        verl_vllm_rollout_dir is None or verl_actor_dir is None):
    print("[patch_verl_agent] FATAL: could not import verl-agent packages "
          f"(agent_system.environments={agent_env_dir}, verl.trainer.ppo="
          f"{verl_ppo_dir}, agent_system.multi_turn_rollout={mt_rollout_dir}, "
          f"verl.utils={verl_utils_dir}, gigpo={gigpo_dir}, "
          f"verl.workers.rollout.vllm_rollout={verl_vllm_rollout_dir}, "
          f"verl.workers.actor={verl_actor_dir}). "
          "Is verl-agent on PYTHONPATH? Aborting.")
    raise SystemExit(1)


# ── Patch 0: fail-closed continuation of an explicitly named W&B run ──────
# Fresh runs retain upstream behaviour.  A continuation that sets WANDB_RUN_ID
# must also opt into ``WANDB_RESUME=must``; passing the values explicitly makes
# the contract independent of SDK environment precedence, and
# allow_val_change permits the audited horizon to change from 20 to 100.
tracking_py = verl_utils_dir / "tracking.py"
P0_WANDB_ANCHOR = (
    "            wandb.init(project=project_name, name=experiment_name, config=config)"
)
P0_WANDB_NEW = (
    "            import os\n"
    "\n"
    "            # P0-wandb-resume-must-v1\n"
    "            _appgen_run_id = os.environ.get('WANDB_RUN_ID')\n"
    "            _appgen_resume = os.environ.get('WANDB_RESUME')\n"
    "            if _appgen_run_id:\n"
    "                if _appgen_resume != 'must':\n"
    "                    raise RuntimeError(\n"
    "                        'WANDB_RUN_ID requires WANDB_RESUME=must for an audited continuation'\n"
    "                    )\n"
    "                print(\n"
    "                    '[patch_verl_agent] resuming exact W&B run ' + _appgen_run_id\n"
    "                )\n"
    "                wandb.init(\n"
    "                    project=project_name, name=experiment_name, config=config,\n"
    "                    id=_appgen_run_id, resume='must', allow_val_change=True,\n"
    "                )\n"
    "            else:\n"
    "                wandb.init(project=project_name, name=experiment_name, config=config)"
)
_apply(
    tracking_py,
    P0_WANDB_ANCHOR,
    P0_WANDB_NEW,
    sentinel="P0-wandb-resume-must-v1",
    label="P0 exact W&B run continuation",
)

# Upgrade both fresh and already-staged P0 v1 trees.  Only ``must`` (resume an
# existing audited identity) and ``never`` (create a supplied new identity,
# failing if it already exists) are legal when an explicit ID is supplied.
P0B_WANDB_NEW = (
    "            # P0-wandb-resume-must-v1 (compatibility marker)\n"
    "            # P0b-wandb-audited-mode-v2\n"
    "            from verl_integration.wandb_contract import init_audited_wandb\n"
    "\n"
    "            init_audited_wandb(\n"
    "                wandb, project_name=project_name,\n"
    "                experiment_name=experiment_name, config=config,\n"
    "            )"
)
_apply(
    tracking_py,
    P0_WANDB_NEW,
    P0B_WANDB_NEW,
    sentinel="P0b-wandb-audited-mode-v2",
    label="P0b audited fresh-or-continuation W&B mode",
)


# ── Patch 1: env_manager.make_envs — add the mobilegui/appgen dispatch arm ──
# Mirror of the search arm (env_manager.py:612-620). The final dispatch
# ``else: print(...) ; exit(1)`` (env_manager.py:697-699) is our insertion anchor.
env_manager_py = agent_env_dir / "env_manager.py"

P1_ANCHOR = (
    "    else:\n"
    '        print("Environment not supported")\n'
    "        exit(1)"
)

P1_NEW = (
    '    elif "mobilegui" in config.env.env_name.lower() or "appgen" in config.env.env_name.lower():\n'
    "        # AppGen mobile-GUI env (our integration). Build train + val\n"
    "        # persistent thread-pool workers exactly like the search arm\n"
    "        # (env_manager.py:612-620); the AppGenEnvironmentManager overrides\n"
    "        # reset() to forward env_kwargs (the per-level spec) just as\n"
    "        # SearchEnvironmentManager does (env_manager.py:53-54).\n"
    "        from verl_integration.mobilegui import build_appgen_envs, appgen_projection\n"
    "        from verl_integration.mobilegui.env_manager import AppGenEnvironmentManager\n"
    "        _envs = build_appgen_envs(seed=config.env.seed, env_num=config.data.train_batch_size, group_n=group_n, is_train=True, env_config=config.env)\n"
    "        _val_envs = build_appgen_envs(seed=config.env.seed + 1000, env_num=config.data.val_batch_size, group_n=1, is_train=False, env_config=config.env)\n"
    "\n"
    "        projection_f = partial(appgen_projection)\n"
    "        envs = AppGenEnvironmentManager(_envs, projection_f, config)\n"
    "        val_envs = AppGenEnvironmentManager(_val_envs, projection_f, config)\n"
    "        return envs, val_envs\n"
    + P1_ANCHOR
)

_apply(
    env_manager_py,
    P1_ANCHOR,
    P1_NEW,
    sentinel='"mobilegui" in config.env.env_name.lower()',
    label="P1 make_envs mobilegui arm",
)


# ── Patch 2: ray_trainer.py — UED bridge construct + env_kwargs inject + report ──
ray_trainer_py = verl_ppo_dir / "ray_trainer.py"
# Category validation needs to preserve the per-trajectory success sample in
# gather_rollout_data before later rollout-loop patches are applied.
rollout_loop_py = mt_rollout_dir / "rollout_loop.py"

# (2a) Construct the UED bridge in __init__, right after envs/traj_collector are
#      stored (ray_trainer.py:419-421). The bridge owns the UEDTeacher +
#      AsyncEnvPool and turns next-round level proposals into env_kwargs rows;
#      it is a no-op (returns None proposals) for non-mobilegui runs.
P2A_ANCHOR = (
    "        self.envs = envs\n"
    "        self.val_envs = val_envs\n"
    "        self.traj_collector = traj_collector"
)

P2A_NEW = (
    P2A_ANCHOR
    + "\n"
    "        # ── UED (PLR/ACCEL) bridge — appgen/UED-GRPO integration ──\n"
    "        # Constructs the UEDTeacher + level pool from config; for any env\n"
    "        # whose name is not mobilegui/appgen it is disabled and\n"
    "        # propose_env_kwargs()/report() are no-ops (returns None), so the\n"
    "        # stock verl envs are unaffected.\n"
    "        try:\n"
    "            from verl_integration.ued_bridge import UEDBridge\n"
    "            self.ued_bridge = UEDBridge.from_config(config)\n"
    "        except Exception as _ued_e:\n"
    "            # AppGen-UED-fail-closed-v28\n"
    "            _ued_env_name = str(getattr(getattr(config, 'env', None), 'env_name', '') or '').lower()\n"
    "            if 'appgen' in _ued_env_name or 'mobilegui' in _ued_env_name:\n"
    "                raise RuntimeError(\n"
    "                    'AppGen/MobileGUI trainer initialization requires UEDBridge'\n"
    "                ) from _ued_e\n"
    "            print(f'[patch_verl_agent] UEDBridge unavailable ({_ued_e}); UED disabled')\n"
    "            self.ued_bridge = None"
)

_apply(
    ray_trainer_py,
    P2A_ANCHOR,
    P2A_NEW,
    sentinel="self.ued_bridge = UEDBridge.from_config(config)",
    label="P2a ray_trainer __init__ UEDBridge",
)

# The live v26/v27 base already contains the older P2a sentinel, so the block
# above is skipped when building an overlay on that tree.  Upgrade its exact
# permissive catch separately; otherwise an AppGen import mismatch silently
# returns a non-curriculum trainer and fails only when held-out rows are read.
P2A_FAIL_CLOSED_ANCHOR = (
    "        except Exception as _ued_e:  # never block trainer init on UED import\n"
    "            print(f'[patch_verl_agent] UEDBridge unavailable ({_ued_e}); UED disabled')\n"
    "            self.ued_bridge = None"
)
P2A_FAIL_CLOSED_NEW = (
    "        except Exception as _ued_e:\n"
    "            # AppGen-UED-fail-closed-v28\n"
    "            _ued_env_name = str(getattr(getattr(config, 'env', None), 'env_name', '') or '').lower()\n"
    "            if 'appgen' in _ued_env_name or 'mobilegui' in _ued_env_name:\n"
    "                raise RuntimeError(\n"
    "                    'AppGen/MobileGUI trainer initialization requires UEDBridge'\n"
    "                ) from _ued_e\n"
    "            print(f'[patch_verl_agent] UEDBridge unavailable ({_ued_e}); UED disabled')\n"
    "            self.ued_bridge = None"
)
_apply(
    ray_trainer_py,
    P2A_FAIL_CLOSED_ANCHOR,
    P2A_FAIL_CLOSED_NEW,
    sentinel="AppGen-UED-fail-closed-v28",
    label="P2a fail closed for AppGen UED initialization",
)

# (2b) Inject per-row env_kwargs onto gen_batch immediately before the
#      agent-environment loop (ray_trainer.py:1081-1087). One env_kwargs dict
#      per dataset row; multi_turn_loop then repeats gen_batch interleaved
#      rollout.n times (rollout_loop.py:504) so each level fills one uid group.
#      propose_env_kwargs(n) returns a list[dict] of length len(gen_batch) or
#      None (UED disabled) -> we leave gen_batch untouched in that case.
P2B_ANCHOR = (
    "                        ################ agent-environment loop ###############\n"
    "                        gen_batch_output = self.traj_collector.multi_turn_loop("
)

P2B_NEW = (
    "                        ################ agent-environment loop ###############\n"
    "                        # UED: attach one task spec per dataset row. The\n"
    "                        # env_kwargs channel is popped onto each env at\n"
    "                        # rollout_loop.py:309 (envs.reset(kwargs=...)); it is\n"
    "                        # listed in non_tensor_batch_keys_to_pop at\n"
    "                        # ray_trainer.py:1062-1067 so it never leaks into gen.\n"
    "                        if getattr(self, 'ued_bridge', None) is not None:\n"
    "                            _ek = self.ued_bridge.propose_env_kwargs(len(gen_batch.batch))\n"
    "                            if _ek is not None:\n"
    "                                gen_batch.non_tensor_batch['env_kwargs'] = np.array(_ek, dtype=object)\n"
    "                        gen_batch_output = self.traj_collector.multi_turn_loop("
)

_apply(
    ray_trainer_py,
    P2B_ANCHOR,
    P2B_NEW,
    sentinel="self.ued_bridge.propose_env_kwargs(len(gen_batch.batch))",
    label="P2b ray_trainer fit env_kwargs inject",
)

# (2bV) _validate: held-out validation levels (HELDOUT_ENVS) — deterministic
#       unseen envs measured every trainer.test_freq steps. report_from_batch
#       runs in fit only, so these rollouts never reach the teacher.
P2BV_ANCHOR = (
    "            ################ agent-environment loop ###############\n"
    "            test_output_gen_batch = self.traj_collector.multi_turn_loop("
)

P2BV_NEW = (
    "            ################ agent-environment loop ###############\n"
    "            if getattr(self, 'ued_bridge', None) is not None:\n"
    "                _vek = self.ued_bridge.heldout_env_kwargs(len(test_gen_batch.batch))\n"
    "                if _vek is not None:\n"
    "                    test_gen_batch.non_tensor_batch['env_kwargs'] = np.array(_vek, dtype=object)\n"
    "            test_output_gen_batch = self.traj_collector.multi_turn_loop("
)

_apply(
    ray_trainer_py,
    P2BV_ANCHOR,
    P2BV_NEW,
    sentinel="self.ued_bridge.heldout_env_kwargs(",
    label="P2bV ray_trainer _validate heldout inject",
)

# (2bC) Preserve each trajectory's binary verified-success outcome instead of
#       only the pooled success rate. Validation uses this alongside the
#       held-out row's category to report exact category successes/totals.
P2BC_GATHER_ANCHOR = (
    "                    for key, value in success_rate.items():\n"
    "                        data[key] = value\n"
    "\n"
    "                    effective_batch.append(data)"
)
P2BC_GATHER_NEW = (
    "                    for key, value in success_rate.items():\n"
    "                        data[key] = value\n"
    "                    _appgen_success_samples = np.asarray(success.get('success_rate', []))\n"
    "                    if len(_appgen_success_samples) != batch_size:\n"
    "                        raise RuntimeError(\n"
    "                            f'per-trajectory success rows={len(_appgen_success_samples)} '\n"
    "                            f'do not match batch_size={batch_size}'\n"
    "                        )\n"
    "                    data['trajectory_success'] = float(_appgen_success_samples[bs])\n"
    "\n"
    "                    effective_batch.append(data)"
)
_apply(
    rollout_loop_py,
    P2BC_GATHER_ANCHOR,
    P2BC_GATHER_NEW,
    sentinel="data['trajectory_success'] = float(_appgen_success_samples[bs])",
    label="P2bC preserve per-trajectory validation success",
)

P2BC_VALIDATE_LISTS_ANCHOR = (
    "        traj_uid_list = []\n"
    "        success_rate_dict = {}"
)
P2BC_VALIDATE_LISTS_NEW = (
    "        traj_uid_list = []\n"
    "        heldout_category_list = []\n"
    "        trajectory_success_list = []\n"
    "        success_rate_dict = {}"
)
_apply(
    ray_trainer_py,
    P2BC_VALIDATE_LISTS_ANCHOR,
    P2BC_VALIDATE_LISTS_NEW,
    sentinel="heldout_category_list = []",
    label="P2bC initialize heldout category validation arrays",
)

P2BC_VALIDATE_APPEND_ANCHOR = (
    "            traj_uid_list.append(test_output_gen_batch.non_tensor_batch['traj_uid'])\n"
    "            # success rate"
)
P2BC_VALIDATE_APPEND_NEW = (
    "            traj_uid_list.append(test_output_gen_batch.non_tensor_batch['traj_uid'])\n"
    "            heldout_category_list.append(test_output_gen_batch.non_tensor_batch['ued_category'])\n"
    "            trajectory_success_list.append(test_output_gen_batch.non_tensor_batch['trajectory_success'])\n"
    "            # success rate"
)
_apply(
    ray_trainer_py,
    P2BC_VALIDATE_APPEND_ANCHOR,
    P2BC_VALIDATE_APPEND_NEW,
    sentinel="trajectory_success_list.append(",
    label="P2bC collect heldout categories and trajectory successes",
)

P2BC_VALIDATE_CONCAT_ANCHOR = (
    "        traj_uids = np.concatenate(traj_uid_list, axis=0)\n"
    "        success_rate = {k: np.mean(v) for k, v in success_rate_dict.items()}"
)
P2BC_VALIDATE_CONCAT_NEW = (
    "        traj_uids = np.concatenate(traj_uid_list, axis=0)\n"
    "        heldout_categories = np.concatenate(heldout_category_list, axis=0)\n"
    "        trajectory_successes = np.concatenate(trajectory_success_list, axis=0).astype(float)\n"
    "        success_rate = {k: np.mean(v) for k, v in success_rate_dict.items()}"
)
_apply(
    ray_trainer_py,
    P2BC_VALIDATE_CONCAT_ANCHOR,
    P2BC_VALIDATE_CONCAT_NEW,
    sentinel="trajectory_successes = np.concatenate(",
    label="P2bC concatenate heldout category validation arrays",
)

P2BC_VALIDATE_METRICS_ANCHOR = (
    "        for k, v in success_rate.items():\n"
    "            metric_dict[f'val/{k}'] = v\n"
    "\n"
    "        return metric_dict"
)
P2BC_VALIDATE_METRICS_NEW = (
    "        for k, v in success_rate.items():\n"
    "            metric_dict[f'val/{k}'] = v\n"
    "\n"
    "        # Exact per-category held-out outcomes, one observation per\n"
    "        # unique trajectory (the generated batch repeats metadata once\n"
    "        # per active action step).\n"
    "        _appgen_cat = heldout_categories[unique_idx]\n"
    "        _appgen_ok = trajectory_successes[unique_idx]\n"
    "        _appgen_total = 0\n"
    "        _appgen_success_total = 0\n"
    "        for _category in sorted(set(str(x) for x in _appgen_cat)):\n"
    "            _mask = np.asarray([str(x) == _category for x in _appgen_cat], dtype=bool)\n"
    "            _n = int(_mask.sum())\n"
    "            _s = int(np.rint(_appgen_ok[_mask].sum()))\n"
    "            _rate = float(_s / _n) if _n else 0.0\n"
    "            _metric_category = ''.join(\n"
    "                ch if (ch.isalnum() or ch in '_-') else '_' for ch in _category\n"
    "            ) or 'unknown'\n"
    "            metric_dict[f'val/category/{_metric_category}/success_count'] = _s\n"
    "            metric_dict[f'val/category/{_metric_category}/task_count'] = _n\n"
    "            metric_dict[f'val/category/{_metric_category}/success_rate'] = _rate\n"
    "            print(\n"
    "                f'[heldout-category] {_category}: {_s}/{_n} '\n"
    "                f'({_rate * 100.0:.2f}%)'\n"
    "            )\n"
    "            _appgen_total += _n\n"
    "            _appgen_success_total += _s\n"
    "        if _appgen_total != len(unique_idx):\n"
    "            raise RuntimeError(\n"
    "                f'heldout category denominator mismatch: categories={_appgen_total} '\n"
    "                f'trajectories={len(unique_idx)}'\n"
    "            )\n"
    "        _appgen_pooled = float(_appgen_success_total / _appgen_total) if _appgen_total else 0.0\n"
    "        if 'success_rate' in success_rate and not np.isclose(\n"
    "            _appgen_pooled, float(success_rate['success_rate']), atol=1e-12\n"
    "        ):\n"
    "            raise RuntimeError(\n"
    "                f'heldout pooled/category success mismatch: '\n"
    "                f'category={_appgen_pooled} global={success_rate[\"success_rate\"]}'\n"
    "            )\n"
    "        print(\n"
    "            f'[heldout-category] pooled: {_appgen_success_total}/{_appgen_total} '\n"
    "            f'({_appgen_pooled * 100.0:.2f}%)'\n"
    "        )\n"
    "\n"
    "        return metric_dict"
)
_apply(
    ray_trainer_py,
    P2BC_VALIDATE_METRICS_ANCHOR,
    P2BC_VALIDATE_METRICS_NEW,
    sentinel="[heldout-category] pooled:",
    label="P2bC report heldout success count/total/rate per category",
)

# (2c) After compute_advantage: (i) compute per-uid mean positive-advantage
#      regret and report it to the teacher (env_id mapping comes from the
#      re-attached non_tensor 'env_id' from patch 3); (ii) PLR-perp — zero the
#      advantages AND response_mask of score_only rows so update_actor
#      (ray_trainer.py:1248-1250) puts no gradient on new/edit levels, while the
#      regret above is still computed from their (pre-zeroing) advantages.
#      Mirrors train_swift.py:1008/1027 (gradient only on replay).
P2C_ANCHOR = (
    "                        batch = compute_advantage(\n"
    "                            batch,\n"
    "                            adv_estimator=self.config.algorithm.adv_estimator,\n"
    "                            gamma=self.config.algorithm.gamma,\n"
    "                            lam=self.config.algorithm.lam,\n"
    "                            num_repeat=self.config.actor_rollout_ref.rollout.n,\n"
    "                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,\n"
    "                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,\n"
    "                            use_pf_ppo=self.config.algorithm.use_pf_ppo,\n"
    "                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,\n"
    "                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,\n"
    "                            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,\n"
    "                            gigpo_mode=self.config.algorithm.gigpo.mode,\n"
    "                            gigpo_enable_similarity= self.config.algorithm.gigpo.enable_similarity,\n"
    "                            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,\n"
    "                        )"
)

P2C_OBSERVABILITY_BLOCK = (
    "                                # AppGen-v28-observability-v1\n"
    "                                # This runs before PLR-perp masking and only\n"
    "                                # reads the post-advantage DataProto.\n"
    "                                from verl_integration.observability import (\n"
    "                                    ObservabilityContractError as _AppGenObsContractError,\n"
    "                                    compute_batch_observability as _appgen_batch_observability,\n"
    "                                )\n"
    "                                try:\n"
    "                                    _appgen_obs = _appgen_batch_observability(\n"
    "                                        batch, self.ued_bridge,\n"
    "                                        expected_group_size=int(self.config.env.rollout.n),\n"
    "                                    )\n"
    "                                except _AppGenObsContractError:\n"
    "                                    raise\n"
    "                                except Exception as _appgen_obs_e:\n"
    "                                    raise RuntimeError(\n"
    "                                        'decision-critical v28 observability failed'\n"
    "                                    ) from _appgen_obs_e\n"
    "                                else:\n"
    "                                    metrics.update(_appgen_obs)\n"
)

P2C_GROUP_GATED_BLOCK = (
    "                                # AppGen-group-gated-credit-v1\n"
    "                                # Opt-in completion-first credit runs on the\n"
    "                                # post-compute, post-observability advantages\n"
    "                                # before PLR/score-only rows are masked.\n"
    "                                import os as _appgen_group_gated_os\n"
    "                                _appgen_group_gated_flag = _appgen_group_gated_os.environ.get(\n"
    "                                    'APPGEN_GROUP_GATED_CREDIT', 'False'\n"
    "                                ).strip().lower()\n"
    "                                if _appgen_group_gated_flag in ('0', 'false', 'no', 'off', ''):\n"
    "                                    metrics['ued/group_gated_credit_enabled'] = 0.0\n"
    "                                else:\n"
    "                                    from verl_integration.group_gated_credit import (\n"
    "                                        apply_group_gated_advantages as _appgen_apply_group_gated_advantages,\n"
    "                                    )\n"
    "                                    metrics.update(\n"
    "                                        _appgen_apply_group_gated_advantages(\n"
    "                                            batch,\n"
    "                                            expected_group_size=int(self.config.env.rollout.n),\n"
    "                                            curriculum_score_mode=str(\n"
    "                                                self.config.env.curriculum_score_mode\n"
    "                                            ),\n"
    "                                        )\n"
    "                                    )\n"
)

P2C_GROUP_GATED_PREFLIGHT_BLOCK = (
    "                        # AppGen-group-gated-preflight-v1\n"
    "                        import os as _appgen_credit_preflight_os\n"
    "                        _appgen_credit_preflight_flag = _appgen_credit_preflight_os.environ.get(\n"
    "                            'APPGEN_GROUP_GATED_CREDIT', 'False'\n"
    "                        ).strip().lower()\n"
    "                        if _appgen_credit_preflight_flag not in (\n"
    "                            '0', 'false', 'no', 'off', '', '1', 'true', 'yes', 'on'\n"
    "                        ):\n"
    "                            raise RuntimeError(\n"
    "                                'APPGEN_GROUP_GATED_CREDIT must be a boolean value, got '\n"
    "                                + repr(_appgen_credit_preflight_flag)\n"
    "                            )\n"
    "                        if _appgen_credit_preflight_flag in ('1', 'true', 'yes', 'on'):\n"
    "                            if getattr(self, 'ued_bridge', None) is None:\n"
    "                                raise RuntimeError('group-gated credit requires an active UED bridge')\n"
    "                            if not bool(getattr(self.config.env, 'dense_reward', False)):\n"
    "                                raise RuntimeError(\n"
    "                                    'group-gated credit requires env.dense_reward=True '\n"
    "                                    'to emit verified terminal components'\n"
    "                                )\n"
    "                            _appgen_credit_required = (\n"
    "                                'env_id', 'uid', 'traj_uid', 'complete_correct',\n"
    "                                'wrong_complete', 'target_reach',\n"
    "                                'target_reached_no_complete', 'app_entry',\n"
    "                                'stateful_same_page', 'route_progress', 'n_steps',\n"
    "                            )\n"
    "                            _appgen_credit_missing = [\n"
    "                                _key for _key in _appgen_credit_required\n"
    "                                if _key not in batch.non_tensor_batch\n"
    "                            ]\n"
    "                            if _appgen_credit_missing:\n"
    "                                raise RuntimeError(\n"
    "                                    'group-gated credit missing rollout metadata: '\n"
    "                                    + repr(_appgen_credit_missing)\n"
    "                                )\n"
    "                            if str(self.config.env.curriculum_score_mode) != 'binary_frontier':\n"
    "                                raise RuntimeError('group-gated credit requires binary_frontier curriculum')\n"
    "                            if 'advantages' not in batch.batch or not bool(\n"
    "                                torch.isfinite(batch.batch['advantages']).all()\n"
    "                            ):\n"
    "                                raise RuntimeError('group-gated credit requires finite computed advantages')\n"
)

P2C_NEW = (
    P2C_ANCHOR
    + "\n"
    "                        # ── UED report + PLR-perp masking (appgen integration) ──\n"
    "                        # Report the per-uid EPISODE-REWARD regret to the teacher\n"
    "                        # (env_id/task_id re-attached at rollout_loop.py:358),\n"
    "                        # then zero score_only/new/edit/padding rows' advantages\n"
    "                        # and loss masks so update_actor puts no pg/kl gradient\n"
    "                        # on them (PLR-perp = gradient on replay only; mirrors\n"
    "                        # train_swift.py:1027 lr=0).\n"
    "                        if getattr(self, 'ued_bridge', None) is not None and \\\n"
    "                                'env_id' in batch.non_tensor_batch:\n"
    "                            # #4 failed-round guard (train_swift.py:2203-2214): do\n"
    "                            # NOT feed PLR from a batch with non-finite advantages\n"
    "                            # (a diverged/NaN update would poison level scores).\n"
    "                            _finite = True\n"
    "                            try:\n"
    "                                if 'advantages' in batch.batch:\n"
    "                                    _finite = bool(torch.isfinite(batch.batch['advantages']).all())\n"
    "                            except Exception:\n"
    "                                _finite = True\n"
    "                            if _finite:\n"
    "                                _ued_rep = self.ued_bridge.report_from_batch(batch)\n"
    "                                # ── UED observability -> wandb/console (per iter) ──\n"
    "                                try:\n"
    "                                    _rv = list((_ued_rep or {}).values())\n"
    "                                    if _rv:\n"
    "                                        metrics['ued/levels_reported'] = float(len(_rv))\n"
    "                                        metrics['ued/mean_reward'] = float(sum(v.get('mean_reward', 0.0) for v in _rv) / len(_rv))\n"
    "                                        metrics['ued/mean_learning_signal'] = float(sum(v.get('learning_signal', 0.0) for v in _rv) / len(_rv))\n"
    "                                        metrics['ued/mean_component_learning_signal'] = float(sum(v.get('component_learning_signal', 0.0) for v in _rv) / len(_rv))\n"
    "                                        _task_total = float(sum(v.get('n_tasks', 0.0) for v in _rv))\n"
    "                                        metrics['ued/mixed_task_frac'] = float(sum(v.get('mixed_tasks', 0.0) for v in _rv) / max(_task_total, 1.0))\n"
    "                                        metrics['ued/all_fail_task_frac'] = float(sum(v.get('all_fail_tasks', 0.0) for v in _rv) / max(_task_total, 1.0))\n"
    "                                        metrics['ued/all_success_task_frac'] = float(sum(v.get('all_success_tasks', 0.0) for v in _rv) / max(_task_total, 1.0))\n"
    "                                        for _ck in ('app_entry', 'target_reach', 'complete_correct', 'wrong_complete', 'target_reached_no_complete'):\n"
    "                                            metrics['ued/mean_' + _ck] = float(sum(v.get(_ck, 0.0) for v in _rv) / len(_rv))\n"
    "                                    if 'score_only' in batch.non_tensor_batch:\n"
    "                                        _sov = [bool(x) for x in batch.non_tensor_batch['score_only']]\n"
    "                                        # P2c-row-fractions-adjust-pad-v2\n"
    "                                        _sov_valid = [not (bool(u) or bool(a)) for u, a in zip(batch.non_tensor_batch.get('ued_pad', [False] * len(_sov)), batch.non_tensor_batch.get('verl_adjust_pad', [False] * len(_sov)))]\n"
    "                                        _sov_denom = max(sum(_sov_valid), 1)\n"
    "                                        metrics['ued/score_only_frac'] = float(sum(ok and value for ok, value in zip(_sov_valid, _sov)) / _sov_denom)\n"
    "                                    if 'ued_mode' in batch.non_tensor_batch:\n"
    "                                        _umv = [str(x) for x in batch.non_tensor_batch['ued_mode']]\n"
    "                                        # P2c-mode-fractions-adjust-pad-v2\n"
    "                                        _urv = [not (bool(u) or bool(a)) for u, a in zip(batch.non_tensor_batch.get('ued_pad', [False] * len(_umv)), batch.non_tensor_batch.get('verl_adjust_pad', [False] * len(_umv)))]\n"
    "                                        _urd = max(sum(_urv), 1)\n"
    "                                        metrics['ued/replay_row_frac'] = float(sum(ok and mode == 'replay' for ok, mode in zip(_urv, _umv)) / _urd)\n"
    "                                        metrics['ued/new_row_frac'] = float(sum(ok and mode != 'replay' for ok, mode in zip(_urv, _umv)) / _urd)\n"
    "                                    if 'ued_pad' in batch.non_tensor_batch:\n"
    "                                        _upv = [bool(x) for x in batch.non_tensor_batch['ued_pad']]\n"
    "                                        metrics['ued/pad_frac'] = float(sum(_upv) / max(len(_upv), 1))\n"
    "                                    _ust = self.ued_bridge.get_stats()\n"
    "                                    if isinstance(_ust, dict):\n"
    "                                        for _uk, _uv in _ust.items():\n"
    "                                            if isinstance(_uv, (int, float)) and not isinstance(_uv, bool):\n"
    "                                                metrics['ued/' + str(_uk)] = float(_uv)\n"
    "                                except Exception:\n"
    "                                    pass\n"
    + P2C_OBSERVABILITY_BLOCK
    + P2C_GROUP_GATED_BLOCK
    + "                            # AppGen-mode-aware-score-only-contract-v37\n"
    "                            if 'ued_mode' in batch.non_tensor_batch and 'score_only' in batch.non_tensor_batch:\n"
    "                                from verl_integration.score_only_mask import find_mode_score_only_contract_violations as _appgen_find_invalid_mode_score_only\n"
    "                                _contract_modes = [str(v) for v in batch.non_tensor_batch['ued_mode']]\n"
    "                                _contract_score_only = [bool(v) for v in batch.non_tensor_batch['score_only']]\n"
    "                                _contract_pad = [\n"
    "                                    bool(u) or bool(a)\n"
    "                                    for u, a in zip(\n"
    "                                        batch.non_tensor_batch.get('ued_pad', [False] * len(_contract_modes)),\n"
    "                                        batch.non_tensor_batch.get('verl_adjust_pad', [False] * len(_contract_modes)),\n"
    "                                    )\n"
    "                                ]\n"
    "                                _contract_plr_perp = bool(getattr(getattr(self.ued_bridge, 'args', None), 'plr_perp', True))\n"
    "                                _bad_contract = _appgen_find_invalid_mode_score_only(\n"
    "                                    _contract_modes, _contract_score_only, _contract_pad,\n"
    "                                    plr_perp=_contract_plr_perp,\n"
    "                                )\n"
    "                                if _bad_contract:\n"
    "                                    raise RuntimeError(\n"
    "                                        f'strict UED mode/mask violation (plr_perp={_contract_plr_perp}): {_bad_contract[:3]}'\n"
    "                                    )\n"
    "                            if ('score_only' in batch.non_tensor_batch or \\\n"
    "                                    'ued_pad' in batch.non_tensor_batch) and \\\n"
    "                                    'advantages' in batch.batch:\n"
    "                                _so = np.zeros(len(batch.non_tensor_batch.get('env_id', [])), dtype=bool)\n"
    "                                if 'score_only' in batch.non_tensor_batch:\n"
    "                                    _so = np.logical_or(_so, np.asarray(\n"
    "                                        [bool(v) for v in batch.non_tensor_batch['score_only']],\n"
    "                                        dtype=bool,\n"
    "                                    ))\n"
    "                                if 'ued_pad' in batch.non_tensor_batch:\n"
    "                                    _so = np.logical_or(_so, np.asarray(\n"
    "                                        [bool(v) for v in batch.non_tensor_batch['ued_pad']],\n"
    "                                        dtype=bool,\n"
    "                                    ))\n"
    "                                if 'verl_adjust_pad' in batch.non_tensor_batch:\n"
    "                                    _so = np.logical_or(_so, np.asarray(\n"
    "                                        [bool(v) for v in batch.non_tensor_batch['verl_adjust_pad']],\n"
    "                                        dtype=bool,\n"
    "                                    ))\n"
    "                                _keep = torch.as_tensor(\n"
    "                                    ~_so,\n"
    "                                    device=batch.batch['advantages'].device,\n"
    "                                ).view(-1, *([1] * (batch.batch['advantages'].dim() - 1)))\n"
    "                                # Zero pg signal and the actor loss mask. In\n"
    "                                # multi-turn dp_actor uses loss_mask for both\n"
    "                                # policy and KL loss, so score_only/padding rows\n"
    "                                # are true no-gradient rows, not KL-only rows.\n"
    "                                batch.batch['advantages'] = batch.batch['advantages'] * _keep\n"
    "                                if 'loss_mask' in batch.batch:\n"
    "                                    _lm_keep = torch.as_tensor(\n"
    "                                        ~_so,\n"
    "                                        device=batch.batch['loss_mask'].device,\n"
    "                                    ).view(-1, *([1] * (batch.batch['loss_mask'].dim() - 1)))\n"
    "                                    batch.batch['loss_mask'] = batch.batch['loss_mask'] * _lm_keep\n"
    "                                if 'response_mask' in batch.batch:\n"
    "                                    _rm_keep = torch.as_tensor(\n"
    "                                        ~_so,\n"
    "                                        device=batch.batch['response_mask'].device,\n"
    "                                    ).view(-1, *([1] * (batch.batch['response_mask'].dim() - 1)))\n"
    "                                    batch.batch['response_mask'] = batch.batch['response_mask'] * _rm_keep"
)

_apply(
    ray_trainer_py,
    P2C_ANCHOR,
    P2C_NEW,
    sentinel="self.ued_bridge.report_from_batch(batch)",
    label="P2c ray_trainer fit UED report + PLR-perp mask",
)

# This preflight is intentionally outside the optional UED-report branch.
# When the v31 feature flag is on, missing bridge/metadata/non-finite
# advantages must abort rather than silently falling back to stock GRPO.
_apply(
    ray_trainer_py,
    P2C_ANCHOR,
    P2C_ANCHOR + "\n" + P2C_GROUP_GATED_PREFLIGHT_BLOCK,
    sentinel="AppGen-group-gated-preflight-v1",
    label="P2c group-gated unconditional preflight",
)

# Existing staged VERL trees already carry the P2c sentinel, so changing only
# P2C_NEW would not install new telemetry.  Upgrade the exact legacy boundary
# after its permissive stats logger; the v28 contract block itself is outside
# that catch and therefore cannot disappear silently.
P2C_OBSERVABILITY_UPGRADE_ANCHOR = (
    "                                except Exception:\n"
    "                                    pass\n"
    "                            if 'ued_mode' in batch.non_tensor_batch and 'score_only' in batch.non_tensor_batch:\n"
)
P2C_OBSERVABILITY_UPGRADE_NEW = (
    "                                except Exception:\n"
    "                                    pass\n"
    + P2C_OBSERVABILITY_BLOCK
    + "                            if 'ued_mode' in batch.non_tensor_batch and 'score_only' in batch.non_tensor_batch:\n"
)
_apply(
    ray_trainer_py,
    P2C_OBSERVABILITY_UPGRADE_ANCHOR,
    P2C_OBSERVABILITY_UPGRADE_NEW,
    sentinel="AppGen-v28-observability-v1",
    label="P2c v28 group/category observability upgrade",
)

# Fresh patches receive this block through P2C_NEW.  Existing staged trees can
# already carry both the report and v28 observability sentinels, so install the
# group-gated call through its own exact post-observability upgrade boundary.
P2C_GROUP_GATED_UPGRADE_ANCHOR = (
    "                                else:\n"
    "                                    metrics.update(_appgen_obs)\n"
    "                            if 'ued_mode' in batch.non_tensor_batch and 'score_only' in batch.non_tensor_batch:\n"
)
P2C_GROUP_GATED_UPGRADE_NEW = (
    "                                else:\n"
    "                                    metrics.update(_appgen_obs)\n"
    + P2C_GROUP_GATED_BLOCK
    + "                            if 'ued_mode' in batch.non_tensor_batch and 'score_only' in batch.non_tensor_batch:\n"
)
_apply(
    ray_trainer_py,
    P2C_GROUP_GATED_UPGRADE_ANCHOR,
    P2C_GROUP_GATED_UPGRADE_NEW,
    sentinel="AppGen-group-gated-credit-v1",
    label="P2c group-gated completion credit upgrade",
)

# Existing staged verl trees may already contain P2c v1, which only masks a
# response_mask that dp_actor ignores when multi_turn=False. Upgrade every tree
# by synthesizing a full loss_mask; P2g then forces dp_actor's loss-mask path.
P2C2_ANCHOR = (
    "                                    batch.batch['response_mask'] = batch.batch['response_mask'] * _rm_keep"
)
P2C2_NEW = (
    P2C2_ANCHOR
    + "\n"
    "                                # P2c-score-only-loss-mask-v2\n"
    "                                from verl_integration.score_only_mask import apply_score_only_loss_mask as _appgen_apply_score_only_loss_mask\n"
    "                                _appgen_apply_score_only_loss_mask(batch, _so)"
)

_apply(
    ray_trainer_py,
    P2C2_ANCHOR,
    P2C2_NEW,
    sentinel="P2c-score-only-loss-mask-v2",
    label="P2c2 ray_trainer synthesize score-only actor loss_mask",
)

P2C2_METRICS_ANCHOR = "                                _appgen_apply_score_only_loss_mask(batch, _so)"
P2C2_METRICS_NEW = (
    P2C2_METRICS_ANCHOR
    + "\n"
    "                                _appgen_lm = batch.batch.get('loss_mask')\n"
    "                                if _appgen_lm is not None:\n"
    "                                    _appgen_so_t = torch.as_tensor(_so, dtype=torch.bool, device=_appgen_lm.device)\n"
    "                                    metrics['ued/masked_loss_tokens'] = float(_appgen_lm[_appgen_so_t].sum().item())\n"
    "                                    metrics['ued/gradient_loss_tokens'] = float(_appgen_lm[~_appgen_so_t].sum().item())\n"
    "                                    metrics['ued/gradient_row_frac'] = float((~_so).sum() / max(len(_so), 1))"
)

_apply(
    ray_trainer_py,
    P2C2_METRICS_ANCHOR,
    P2C2_METRICS_NEW,
    sentinel="metrics['ued/masked_loss_tokens']",
    label="P2c2b log gradient-bearing actor mask strength",
)

# Upgrade already-patched staged verl trees with explicit new/replay
# observability and a fail-closed mode->score_only invariant.  Fresh images get
# the same code through P2C_NEW above; these upgrades make the operation
# idempotent for B200's persistent staged tree.
P2C_MODE_METRICS_ANCHOR = (
    "                                        metrics['ued/score_only_frac'] = float(sum(_sov) / max(len(_sov), 1))"
)
P2C_MODE_METRICS_NEW = (
    "                                        # P2c-row-fractions-adjust-pad-v2\n"
    "                                        _sov_valid = [not (bool(u) or bool(a)) for u, a in zip(batch.non_tensor_batch.get('ued_pad', [False] * len(_sov)), batch.non_tensor_batch.get('verl_adjust_pad', [False] * len(_sov)))]\n"
    "                                        _sov_denom = max(sum(_sov_valid), 1)\n"
    "                                        metrics['ued/score_only_frac'] = float(sum(ok and value for ok, value in zip(_sov_valid, _sov)) / _sov_denom)\n"
    "                                    if 'ued_mode' in batch.non_tensor_batch:\n"
    "                                        _umv = [str(x) for x in batch.non_tensor_batch['ued_mode']]\n"
    "                                        # P2c-mode-fractions-adjust-pad-v2\n"
    "                                        _urv = [not (bool(u) or bool(a)) for u, a in zip(batch.non_tensor_batch.get('ued_pad', [False] * len(_umv)), batch.non_tensor_batch.get('verl_adjust_pad', [False] * len(_umv)))]\n"
    "                                        _urd = max(sum(_urv), 1)\n"
    "                                        metrics['ued/replay_row_frac'] = float(sum(ok and mode == 'replay' for ok, mode in zip(_urv, _umv)) / _urd)\n"
    "                                        metrics['ued/new_row_frac'] = float(sum(ok and mode != 'replay' for ok, mode in zip(_urv, _umv)) / _urd)"
)
_apply(
    ray_trainer_py,
    P2C_MODE_METRICS_ANCHOR,
    P2C_MODE_METRICS_NEW,
    sentinel="metrics['ued/new_row_frac']",
    label="P2c2c log strict new/replay row fractions",
)

# Upgrade persistent staged verl trees that already carry the older P2c2c
# sentinel.  Editing only the fresh patch strings above would otherwise leave
# their W&B fractions contaminated by adjust_batch(mode=copy) duplicate rows.
P2C_ROW_FRACTIONS_SCORE_V2_ANCHOR = (
    "                                        metrics['ued/score_only_frac'] = float(sum(_sov) / max(len(_sov), 1))"
)
P2C_ROW_FRACTIONS_SCORE_V2_NEW = (
    "                                        # P2c-row-fractions-adjust-pad-v2\n"
    "                                        _sov_valid = [not (bool(u) or bool(a)) for u, a in zip(batch.non_tensor_batch.get('ued_pad', [False] * len(_sov)), batch.non_tensor_batch.get('verl_adjust_pad', [False] * len(_sov)))]\n"
    "                                        _sov_denom = max(sum(_sov_valid), 1)\n"
    "                                        metrics['ued/score_only_frac'] = float(sum(ok and value for ok, value in zip(_sov_valid, _sov)) / _sov_denom)"
)
_apply(
    ray_trainer_py,
    P2C_ROW_FRACTIONS_SCORE_V2_ANCHOR,
    P2C_ROW_FRACTIONS_SCORE_V2_NEW,
    sentinel="P2c-row-fractions-adjust-pad-v2",
    label="P2c2c2 exclude adjust padding from score-only fraction",
)

P2C_ROW_FRACTIONS_MODE_V2_ANCHOR = (
    "                                        _urv = [not bool(x) for x in batch.non_tensor_batch.get('ued_pad', [False] * len(_umv))]"
)
P2C_ROW_FRACTIONS_MODE_V2_NEW = (
    "                                        # P2c-mode-fractions-adjust-pad-v2\n"
    "                                        _urv = [not (bool(u) or bool(a)) for u, a in zip(batch.non_tensor_batch.get('ued_pad', [False] * len(_umv)), batch.non_tensor_batch.get('verl_adjust_pad', [False] * len(_umv)))]"
)
_apply(
    ray_trainer_py,
    P2C_ROW_FRACTIONS_MODE_V2_ANCHOR,
    P2C_ROW_FRACTIONS_MODE_V2_NEW,
    sentinel="P2c-mode-fractions-adjust-pad-v2",
    label="P2c2c3 exclude adjust padding from new/replay fractions",
)

_p2c_row_fraction_source = ray_trainer_py.read_text()
_p2c_row_fraction_required = (
    "P2c-row-fractions-adjust-pad-v2",
    "P2c-mode-fractions-adjust-pad-v2",
)
_p2c_row_fraction_missing = [
    marker
    for marker in _p2c_row_fraction_required
    if marker not in _p2c_row_fraction_source
]
if _p2c_row_fraction_missing:
    print(
        "[patch_verl_agent] FATAL: incomplete P2c row-fraction padding patch: "
        f"{_p2c_row_fraction_missing}"
    )
    raise SystemExit(1)

P2C_MODE_CONTRACT_OLD_SIMPLE = (
    "                            if 'ued_mode' in batch.non_tensor_batch and 'score_only' in batch.non_tensor_batch:\n"
    "                                _contract_modes = [str(v) for v in batch.non_tensor_batch['ued_mode']]\n"
    "                                _contract_score_only = [bool(v) for v in batch.non_tensor_batch['score_only']]\n"
    "                                _contract_pad = [bool(v) for v in batch.non_tensor_batch.get('ued_pad', [False] * len(_contract_modes))]\n"
    "                                _bad_contract = [\n"
    "                                    (mode, score_only)\n"
    "                                    for mode, score_only, is_pad in zip(_contract_modes, _contract_score_only, _contract_pad)\n"
    "                                    if not is_pad and score_only != (mode not in ('replay', 'simple'))\n"
    "                                ]\n"
    "                                if _bad_contract:\n"
    "                                    raise RuntimeError(f'strict PLR-perp mode/mask violation: {_bad_contract[:3]}')\n"
)
P2C_MODE_CONTRACT_OLD_REPLAY = P2C_MODE_CONTRACT_OLD_SIMPLE.replace(
    "score_only != (mode not in ('replay', 'simple'))",
    "score_only != (mode != 'replay')",
)
P2C_MODE_CONTRACT_AWARE = (
    "                            # AppGen-mode-aware-score-only-contract-v37\n"
    "                            if 'ued_mode' in batch.non_tensor_batch and 'score_only' in batch.non_tensor_batch:\n"
    "                                from verl_integration.score_only_mask import find_mode_score_only_contract_violations as _appgen_find_invalid_mode_score_only\n"
    "                                _contract_modes = [str(v) for v in batch.non_tensor_batch['ued_mode']]\n"
    "                                _contract_score_only = [bool(v) for v in batch.non_tensor_batch['score_only']]\n"
    "                                _contract_pad = [\n"
    "                                    bool(u) or bool(a)\n"
    "                                    for u, a in zip(\n"
    "                                        batch.non_tensor_batch.get('ued_pad', [False] * len(_contract_modes)),\n"
    "                                        batch.non_tensor_batch.get('verl_adjust_pad', [False] * len(_contract_modes)),\n"
    "                                    )\n"
    "                                ]\n"
    "                                _contract_plr_perp = bool(getattr(getattr(self.ued_bridge, 'args', None), 'plr_perp', True))\n"
    "                                _bad_contract = _appgen_find_invalid_mode_score_only(\n"
    "                                    _contract_modes, _contract_score_only, _contract_pad,\n"
    "                                    plr_perp=_contract_plr_perp,\n"
    "                                )\n"
    "                                if _bad_contract:\n"
    "                                    raise RuntimeError(\n"
    "                                        f'strict UED mode/mask violation (plr_perp={_contract_plr_perp}): {_bad_contract[:3]}'\n"
    "                                    )\n"
)
for _legacy_name, _legacy_contract in (
    ("simple", P2C_MODE_CONTRACT_OLD_SIMPLE),
    ("replay", P2C_MODE_CONTRACT_OLD_REPLAY),
):
    _apply(
        ray_trainer_py,
        _legacy_contract,
        P2C_MODE_CONTRACT_AWARE,
        sentinel="AppGen-mode-aware-score-only-contract-v37",
        label=f"P2c2d upgrade {_legacy_name} legacy mode/mask validator",
    )

P2C_MODE_CONTRACT_ANCHOR = (
    "                            if ('score_only' in batch.non_tensor_batch or \\\n"
    "                                    'ued_pad' in batch.non_tensor_batch) and \\\n"
    "                                    'advantages' in batch.batch:"
)
P2C_MODE_CONTRACT_NEW = (
    P2C_MODE_CONTRACT_AWARE
    + P2C_MODE_CONTRACT_ANCHOR
)
_apply(
    ray_trainer_py,
    P2C_MODE_CONTRACT_ANCHOR,
    P2C_MODE_CONTRACT_NEW,
    sentinel="AppGen-mode-aware-score-only-contract-v37",
    label="P2c2d enforce strict new/replay actor-mask contract",
)
_p2c_contract_source = ray_trainer_py.read_text()
_p2c_stale_predicates = [
    predicate
    for predicate in (
        "score_only != (mode != 'replay')",
        "score_only != (mode not in ('replay', 'simple'))",
    )
    if predicate in _p2c_contract_source
]
if _p2c_stale_predicates:
    print("[patch_verl_agent] FATAL: stale mode/mask validators remain: "
          f"{_p2c_stale_predicates}")
    raise SystemExit(1)


_apply(
    ray_trainer_py,
    "metrics['ued/mean_' + _ck] = float(",
    "metrics['ued/current_mean_' + _ck] = float(",
    sentinel="metrics['ued/current_mean_' + _ck] = float(",
    label="P2c3 disambiguate current UED component metrics",
)

_apply(
    ray_trainer_py,
    "metrics['ued/' + str(_uk)] = float(_uv)",
    "metrics['ued/buffer_' + str(_uk)] = float(_uv)",
    sentinel="metrics['ued/buffer_' + str(_uk)] = float(_uv)",
    label="P2c4 namespace UED buffer metrics",
)

P2C5_ANCHOR = (
    "                                if 'ued_pad' in batch.non_tensor_batch:\n"
    "                                    _so = np.logical_or(_so, np.asarray(\n"
    "                                        [bool(v) for v in batch.non_tensor_batch['ued_pad']],\n"
    "                                        dtype=bool,\n"
    "                                    ))"
)
P2C5_NEW = (
    P2C5_ANCHOR
    + "\n"
    "                                if 'verl_adjust_pad' in batch.non_tensor_batch:\n"
    "                                    _so = np.logical_or(_so, np.asarray(\n"
    "                                        [bool(v) for v in batch.non_tensor_batch['verl_adjust_pad']],\n"
    "                                        dtype=bool,\n"
    "                                    ))"
)

_apply(
    ray_trainer_py,
    P2C5_ANCHOR,
    P2C5_NEW,
    sentinel="[bool(v) for v in batch.non_tensor_batch['verl_adjust_pad']]",
    label="P2c5 mask adjust_batch copy padding",
)

# (2h) adjust_batch(mode=copy) appends up to world-size-1 duplicated step rows.
# Mark only that suffix so P2c excludes it from actor loss and UED reporting.
P2H_ANCHOR = (
    "                    batch = adjust_batch(self.config, batch)\n"
    "\n"
    "                    batch.batch[\"response_mask\"] = compute_response_mask(batch)"
)
P2H_NEW = (
    "                    _appgen_pre_adjust_n = len(batch)\n"
    "                    batch = adjust_batch(self.config, batch)\n"
    "                    batch.batch[\"response_mask\"] = compute_response_mask(batch)\n"
    "                    _appgen_adjust_pad = np.zeros(len(batch), dtype=bool)\n"
    "                    if len(batch) > _appgen_pre_adjust_n:\n"
    "                        _appgen_adjust_pad[_appgen_pre_adjust_n:] = True\n"
    "                    batch.non_tensor_batch['verl_adjust_pad'] = _appgen_adjust_pad\n"
    "                    if _appgen_adjust_pad.any():\n"
    "                        _appgen_adjust_pad_t = torch.as_tensor(\n"
    "                            _appgen_adjust_pad, dtype=torch.bool,\n"
    "                            device=batch.batch['response_mask'].device,\n"
    "                        )\n"
    "                        batch.batch['response_mask'][_appgen_adjust_pad_t] = 0"
)

_apply(
    ray_trainer_py,
    P2H_ANCHOR,
    P2H_NEW,
    sentinel="_appgen_adjust_pad = np.zeros(len(batch), dtype=bool)",
    label="P2h mark adjust_batch copied rows as padding",
)

# (2i) Score-only log-prob fast path.  A strict PLR-perp score-only round has
# no actor update and use_kl_in_reward=False in the AppGen recipe, so neither
# actor old-log-probs nor reference log-probs participate in reward, GiGPO, or
# the UED report.  The v22 H200 trace spent 598.5 s + 484.7 s and retained
# large DataProto objects for these two no-op RPCs.  Skip them only when every
# expanded row is score_only AND KL is not part of the reward.  Mixed replay
# rounds keep the upstream PPO/KL path byte-for-byte.
P2I_ANCHOR = '''                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            rollout_old_log_probs = batch.batch["rollout_log_probs"]
                            actor_old_log_probs = batch.batch["old_log_probs"]
                            attention_mask = batch.batch["attention_mask"]
                            responses = batch.batch["responses"]
                            response_length = responses.size(1)
                            response_mask = attention_mask[:, -response_length:]

                            rollout_probs = torch.exp(rollout_old_log_probs)
                            actor_probs = torch.exp(actor_old_log_probs)
                            rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                            rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                            rollout_probs_diff_max = torch.max(rollout_probs_diff)
                            rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                            rollout_probs_diff_std = torch.std(rollout_probs_diff)
                            metrics.update(
                                {
                                    "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                    "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                    "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                }
                            )

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)
'''

P2I_NEW = '''                    # P2i-score-only-logprob-fastpath-v1
                    _appgen_score_only_flags = [
                        bool(v) for v in batch.non_tensor_batch.get('score_only', [])
                    ]
                    _appgen_score_only_logprob_fastpath = bool(
                        _appgen_score_only_flags
                        and all(_appgen_score_only_flags)
                        and not bool(self.config.algorithm.use_kl_in_reward)
                    )
                    metrics['ued/score_only_logprob_fastpath'] = float(
                        _appgen_score_only_logprob_fastpath
                    )

                    # Recompute PPO old/ref log-probs only for a gradient-bearing
                    # mixed/replay batch.  Reward, GiGPO advantage, and UED report
                    # remain below this block and therefore run on both paths.
                    if not _appgen_score_only_logprob_fastpath:
                        with _timer("old_log_prob", timing_raw):
                            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                            entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                            old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                            metrics.update(old_log_prob_metrics)
                            old_log_prob.batch.pop("entropys")
                            batch = batch.union(old_log_prob)

                            if "rollout_log_probs" in batch.batch.keys():
                                # TODO: we may want to add diff of probs too.
                                rollout_old_log_probs = batch.batch["rollout_log_probs"]
                                actor_old_log_probs = batch.batch["old_log_probs"]
                                attention_mask = batch.batch["attention_mask"]
                                responses = batch.batch["responses"]
                                response_length = responses.size(1)
                                response_mask = attention_mask[:, -response_length:]

                                rollout_probs = torch.exp(rollout_old_log_probs)
                                actor_probs = torch.exp(actor_old_log_probs)
                                rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                                rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                                rollout_probs_diff_max = torch.max(rollout_probs_diff)
                                rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                                rollout_probs_diff_std = torch.std(rollout_probs_diff)
                                metrics.update(
                                    {
                                        "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                        "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                        "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                    }
                                )

                        if self.use_reference_policy:
                            # compute reference log_prob
                            with _timer("ref", timing_raw):
                                if not self.ref_in_actor:
                                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                else:
                                    ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                                batch = batch.union(ref_log_prob)
                    else:
                        print('[patch_verl_agent] score-only fast path: skipped old/ref log-prob RPCs')
'''

_apply(
    ray_trainer_py,
    P2I_ANCHOR,
    P2I_NEW,
    sentinel="P2i-score-only-logprob-fastpath-v1",
    label="P2i skip old/ref log-prob RPCs for all-score-only batch",
)

# (2j) The fit loop is one long Python frame, so large DataProto/tensor locals
# otherwise survive into the next iteration.  Release them only after all
# metrics, validation, checkpointing, and logger consumers have completed.
# This is intentionally non-final-only: the final path immediately returns.
P2J_ANCHOR = (
    "                # TODO: make a canonical logger that supports various backend\n"
    "                logger.log(data=metrics, step=self.global_steps)\n"
    "\n"
    "                progress_bar.update(1)"
)

P2J_NEW = (
    "                # TODO: make a canonical logger that supports various backend\n"
    "                logger.log(data=metrics, step=self.global_steps)\n"
    "\n"
    "                # P2j-iteration-ref-gc-v1: the enclosing fit() frame lives\n"
    "                # for the whole run, so explicitly clear heavyweight locals\n"
    "                # before the next rollout.  Each conditional `del` compiles\n"
    "                # to DELETE_FAST (unlike mutating locals()), and gc.collect()\n"
    "                # then releases cyclic DataProto/Ray serialization graphs.\n"
    "                if not is_last_step:\n"
    "                    if 'batch' in locals(): del batch\n"
    "                    if 'batch_dict' in locals(): del batch_dict\n"
    "                    if 'gen_batch' in locals(): del gen_batch\n"
    "                    if 'gen_batch_output' in locals(): del gen_batch_output\n"
    "                    if 'old_log_prob' in locals(): del old_log_prob\n"
    "                    if 'ref_log_prob' in locals(): del ref_log_prob\n"
    "                    if 'reward_tensor' in locals(): del reward_tensor\n"
    "                    if 'step_rewards_tensor' in locals(): del step_rewards_tensor\n"
    "                    if 'actor_output' in locals(): del actor_output\n"
    "                    if 'critic_output' in locals(): del critic_output\n"
    "                    if 'values' in locals(): del values\n"
    "                    if 'future_reward' in locals(): del future_reward\n"
    "                    if 'reward_baseline_tensor' in locals(): del reward_baseline_tensor\n"
    "                    if 'reward_extra_infos_dict' in locals(): del reward_extra_infos_dict\n"
    "                    if 'entropys' in locals(): del entropys\n"
    "                    if 'response_masks' in locals(): del response_masks\n"
    "                    if 'rollout_old_log_probs' in locals(): del rollout_old_log_probs\n"
    "                    if 'actor_old_log_probs' in locals(): del actor_old_log_probs\n"
    "                    if 'rollout_probs' in locals(): del rollout_probs\n"
    "                    if 'actor_probs' in locals(): del actor_probs\n"
    "                    if 'rollout_probs_diff' in locals(): del rollout_probs_diff\n"
    "                    import gc as _appgen_gc\n"
    "                    _appgen_gc.collect()\n"
    "                    print('[patch_verl_agent] released iteration batch refs + gc')\n"
    "\n"
    "                progress_bar.update(1)"
)

_apply(
    ray_trainer_py,
    P2J_ANCHOR,
    P2J_NEW,
    sentinel="P2j-iteration-ref-gc-v1",
    label="P2j release per-iteration DataProto refs after logger",
)

# (2d) Persist the UED teacher_state.json next to every model checkpoint so a
#      restart restores the (model, PLR-buffer) PAIR — buffer scores/visits/EWMA/
#      staleness — instead of resuming the model onto a cold, unscored buffer
#      (mirrors train_swift.py:2242-2251). Injected into _save_checkpoint right
#      after the dataloader is saved (ray_trainer.py:935-936).
P2D_ANCHOR = (
    "        dataloader_state_dict = self.train_dataloader.state_dict()\n"
    "        torch.save(dataloader_state_dict, dataloader_local_path)"
)

P2D_NEW = (
    P2D_ANCHOR
    + "\n"
    "        # ── #3 UED teacher-state persistence (appgen integration) ──\n"
    "        if getattr(self, 'ued_bridge', None) is not None:\n"
    "            try:\n"
    "                self.ued_bridge.save(os.path.join(local_global_step_folder, 'teacher_state.json'))\n"
    "            except Exception as _ued_save_e:\n"
    "                print(f'[patch_verl_agent] UED teacher_state save failed: {_ued_save_e}')"
)

_apply(
    ray_trainer_py,
    P2D_ANCHOR,
    P2D_NEW,
    sentinel="UED teacher_state save failed",
    label="P2d ray_trainer _save_checkpoint teacher_state",
)

# A partial actor-only checkpoint is not a valid AppGen resume point.  Older
# images logged teacher-state failures and continued, so upgrade that already-
# patched block to fail the checkpoint/Job closed.
P2D_FAIL_CLOSED_ANCHOR = (
    "            except Exception as _ued_save_e:\n"
    "                print(f'[patch_verl_agent] UED teacher_state save failed: {_ued_save_e}')"
)
P2D_FAIL_CLOSED_NEW = (
    "            except Exception as _ued_save_e:\n"
    "                # P2d-fail-closed-teacher-state-v1\n"
    "                print(f'[patch_verl_agent] UED teacher_state save failed: {_ued_save_e}')\n"
    "                raise"
)
_apply(
    ray_trainer_py,
    P2D_FAIL_CLOSED_ANCHOR,
    P2D_FAIL_CLOSED_NEW,
    sentinel="P2d-fail-closed-teacher-state-v1",
    label="P2d fail closed on teacher_state save",
)

# (2e) Restore the paired teacher_state on resume, right after the resume folder
#      is resolved (ray_trainer.py:975). No-op when the file is absent (fresh run
#      / pre-#3 checkpoints).
P2E_ANCHOR = '        print(f"Resuming from {global_step_folder}")'

P2E_NEW = (
    P2E_ANCHOR
    + "\n"
    "        # ── #3 UED teacher-state restore (appgen) — pair with model ckpt ──\n"
    "        if getattr(self, 'ued_bridge', None) is not None:\n"
    "            _ued_ts = os.path.join(global_step_folder, 'teacher_state.json')\n"
    "            if os.path.exists(_ued_ts):\n"
    "                try:\n"
    "                    self.ued_bridge.load(_ued_ts)\n"
    "                    print(f'[patch_verl_agent] restored UED teacher_state from {_ued_ts}')\n"
    "                    # #1 warmup resume: the __init__ warmup queue was built on\n"
    "                    # the FRESH preload buffer; teacher.load just REPLACED it, so\n"
    "                    # rebuild against the restored buffer => only still-unscored\n"
    "                    # (n_visits==0) levels re-queue. Guard on _warmup_rows so we\n"
    "                    # only rebuild when upfront_score was enabled.\n"
    "                    if hasattr(self.ued_bridge, '_warmup_rows'):\n"
    "                        self.ued_bridge._build_warmup_queue()\n"
    "                except Exception as _ued_load_e:\n"
    "                    print(f'[patch_verl_agent] UED teacher_state load failed: {_ued_load_e}')"
)

_apply(
    ray_trainer_py,
    P2E_ANCHOR,
    P2E_NEW,
    sentinel="restored UED teacher_state from",
    label="P2e ray_trainer _load_checkpoint teacher_state",
)

# Resuming the model/optimizer with a fresh teacher is a silent semantic fork.
# Make restore errors fatal instead of allowing that mixed state to train.
P2E_FAIL_CLOSED_ANCHOR = (
    "                except Exception as _ued_load_e:\n"
    "                    print(f'[patch_verl_agent] UED teacher_state load failed: {_ued_load_e}')"
)
P2E_FAIL_CLOSED_NEW = (
    "                except Exception as _ued_load_e:\n"
    "                    # P2e-fail-closed-teacher-state-v1\n"
    "                    print(f'[patch_verl_agent] UED teacher_state load failed: {_ued_load_e}')\n"
    "                    raise"
)
_apply(
    ray_trainer_py,
    P2E_FAIL_CLOSED_ANCHOR,
    P2E_FAIL_CLOSED_NEW,
    sentinel="P2e-fail-closed-teacher-state-v1",
    label="P2e fail closed on teacher_state restore",
)

# (2g) Skip actor update entirely when ALL rows are score_only (upfront warmup).
#      P2c zeros advantages for score_only rows, but kl_loss + entropy_loss still
#      apply gradients and cause model drift during warmup. The v3 equivalent
#      (train_swift.py lr=0 warmup) applies NO gradient at all. This patch wraps
#      the update_actor call so the model stays frozen during score_only steps.
P2G_ANCHOR = (
    "                    # implement critic warmup\n"
    "                    if self.config.trainer.critic_warmup <= self.global_steps:\n"
    "                        # update actor\n"
    '                        with _timer("update_actor", timing_raw):\n'
    '                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable\n'
    "                            actor_output = self.actor_rollout_wg.update_actor(batch)\n"
    '                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])\n'
    "                        metrics.update(actor_output_metrics)"
)

P2G_NEW = (
    "                    # implement critic warmup\n"
    "                    if self.config.trainer.critic_warmup <= self.global_steps:\n"
    "                        # ── score_only guard (appgen integration) ──\n"
    "                        # When ALL rows are score_only (upfront warmup / PLR-perp\n"
    "                        # new-only batch), skip the actor update entirely so the\n"
    "                        # model stays frozen — kl_loss + entropy_loss would otherwise\n"
    "                        # drift the model even with advantages zeroed (P2c).\n"
    "                        _all_score_only = False\n"
    "                        if 'score_only' in batch.non_tensor_batch:\n"
    "                            _all_score_only = all(bool(v) for v in batch.non_tensor_batch['score_only'])\n"
    "                        if _all_score_only:\n"
    "                            actor_output = None\n"
    "                            print('[patch_verl_agent] skipping update_actor: all rows score_only')\n"
    "                        else:\n"
    "                            # update actor. If rollout produced loss_mask,\n"
    "                            # force dp_actor's multi_turn path so P2c's\n"
    "                            # score_only/padding mask is used for PG,\n"
    "                            # entropy, and KL. The config flag can be false\n"
    "                            # even though the multi-turn rollout loop emits\n"
    "                            # loss_mask.\n"
    '                            with _timer("update_actor", timing_raw):\n'
    '                                batch.meta_info["multi_turn"] = bool(self.config.actor_rollout_ref.rollout.multi_turn.enable) or ("loss_mask" in batch.batch)\n'
    "                                actor_output = self.actor_rollout_wg.update_actor(batch)\n"
    "                        actor_output_metrics = reduce_metrics(actor_output.meta_info['metrics']) if actor_output is not None else {}\n"
    "                        metrics.update(actor_output_metrics)"
)

_apply(
    ray_trainer_py,
    P2G_ANCHOR,
    P2G_NEW,
    sentinel="skipping update_actor: all rows score_only",
    label="P2g ray_trainer skip update_actor for score_only",
)

# (2k) dp_actor records actor/kl_loss by assignment inside the micro-batch
# loop. With ppo_micro_batch_size_per_gpu=1, the last micro-batch can be a
# verl_adjust_pad row whose loss mask is all zero, so the exported metric is
# exactly zero even though preceding real rows received a fixed-reference KL
# penalty. Accumulate the penalty numerator and active-token denominator over
# every micro-batch and expose their ratio once at the end. This changes only
# telemetry; the policy_loss expression and gradient are untouched.
dp_actor_py = verl_actor_dir / "dp_actor.py"

P2K_INIT_ANCHOR = (
    "        metrics = {}\n"
    "        for epoch in range(self.config.ppo_epochs):"
)
P2K_INIT_NEW = (
    "        metrics = {}\n"
    "        # P2k-active-token-fixed-ref-kl-v1\n"
    "        _appgen_ref_kl_numerator = 0.0\n"
    "        _appgen_ref_kl_active_tokens = 0.0\n"
    "        for epoch in range(self.config.ppo_epochs):"
)
_apply(
    dp_actor_py,
    P2K_INIT_ANCHOR,
    P2K_INIT_NEW,
    sentinel="P2k-active-token-fixed-ref-kl-v1",
    label="P2k initialise active-token fixed-reference KL accumulators",
)

P2K_ACCUM_ANCHOR = (
    '                        metrics["actor/kl_loss"] = kl_loss.detach().item()\n'
    '                        metrics["actor/kl_coef"] = self.config.kl_loss_coef'
)
P2K_ACCUM_NEW = (
    "                        # P2k accumulates across every real micro-batch;\n"
    "                        # zero-mask adjust padding contributes neither\n"
    "                        # numerator nor denominator.\n"
    "                        _appgen_ref_kl_numerator += float(\n"
    "                            (kld * response_mask).sum().detach().item()\n"
    "                        )\n"
    "                        _appgen_ref_kl_active_tokens += float(\n"
    "                            response_mask.sum().detach().item()\n"
    "                        )"
)
_apply(
    dp_actor_py,
    P2K_ACCUM_ANCHOR,
    P2K_ACCUM_NEW,
    sentinel="_appgen_ref_kl_numerator += float(",
    label="P2k replace last-microbatch KL metric with active-token accumulation",
)

P2K_FINAL_ANCHOR = (
    "        self.actor_optimizer.zero_grad()\n"
    "        return metrics"
)
P2K_FINAL_NEW = (
    "        self.actor_optimizer.zero_grad()\n"
    "        if self.config.use_kl_loss:\n"
    "            _appgen_ref_kl_active = (\n"
    "                _appgen_ref_kl_numerator\n"
    "                / max(_appgen_ref_kl_active_tokens, 1.0)\n"
    "            )\n"
    "            append_to_dict(metrics, {\n"
    "                'actor/kl_loss': _appgen_ref_kl_active,\n"
    "                'actor/kl_coef': self.config.kl_loss_coef,\n"
    "                'actor/ref_kl_active_token': _appgen_ref_kl_active,\n"
    "                'actor/ref_kl_active_tokens': _appgen_ref_kl_active_tokens,\n"
    "            })\n"
    "        return metrics"
)
_apply(
    dp_actor_py,
    P2K_FINAL_ANCHOR,
    P2K_FINAL_NEW,
    sentinel="'actor/ref_kl_active_token': _appgen_ref_kl_active",
    label="P2k emit active-token fixed-reference KL metric",
)

# (2f) #6 KL reference-model refresh: re-pin the KL reference to the JUST-SAVED
#      actor checkpoint so KL(policy || ref) measures RECENT drift, not unbounded
#      drift from the frozen SFT init (mirrors train_swift.py:2147-2154). Tied to
#      the save boundary (the actor ckpt that was just written by _save_checkpoint),
#      so it refreshes every trainer.save_freq iterations when +env.ref_refresh is
#      set. Needs a SEPARATE ref worker (use_kl_loss=True -> RefPolicy worker with
#      .load_checkpoint, main_ppo.py:142 / fsdp_workers.py:789). Guarded: no-op when
#      disabled / no ref worker / ckpt missing, and a failure never aborts training.
P2F_ANCHOR = (
    '                        with _timer("save_checkpoint", timing_raw):\n'
    "                            self._save_checkpoint()"
)

P2F_NEW = (
    P2F_ANCHOR
    + "\n"
    "                            if getattr(self, 'ued_bridge', None) is not None \\\n"
    "                                    and getattr(self, 'ref_policy_wg', None) is not None \\\n"
    "                                    and bool(self.config.env.get('ref_refresh', False)):\n"
    "                                try:\n"
    "                                    _ued_actor_ck = os.path.join(self.config.trainer.default_local_dir, f'global_step_{self.global_steps}', 'actor')\n"
    "                                    if os.path.exists(_ued_actor_ck):\n"
    "                                        self.ref_policy_wg.load_checkpoint(_ued_actor_ck)\n"
    "                                        print(f'[patch_verl_agent] refreshed KL ref from actor @ step {self.global_steps}')\n"
    "                                except Exception as _ued_rr_e:\n"
    "                                    print(f'[patch_verl_agent] KL ref refresh failed: {_ued_rr_e}')"
)

_apply(
    ray_trainer_py,
    P2F_ANCHOR,
    P2F_NEW,
    sentinel="refreshed KL ref from actor",
    label="P2f ray_trainer fit KL ref refresh",
)


# ── Patch 3: rollout_loop.py — UED rows + external truncation finalizer ──
# env_kwargs is popped at the reset site (rollout_loop.py:309) and is therefore
# gone by the time the per-step batch is assembled. We (3a) capture the popped
# list at the reset site into per-row env_id/task_id/score_only/ued_pad arrays,
# then (3b) attach those arrays onto batch.non_tensor_batch right where
# uid/traj_uid are attached (rollout_loop.py:358-359) so to_list_of_dict (:391)
# carries them through the collate in gather_rollout_data (:281) and the batch
# swap at ray_trainer.py:1109.
rollout_loop_py = mt_rollout_dir / "rollout_loop.py"

# (3a) capture at the pop site. Original line (rollout_loop.py:309):
P3A_ANCHOR = (
    "        # Initial observations from the environment\n"
    "        obs, infos = envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))"
)

P3A_NEW = (
    "        # Initial observations from the environment\n"
    "        # UED: snapshot the popped env_kwargs so env/task/category/mode\n"
    "        # /padding metadata can be re-attached per step below.\n"
    "        # These fields must survive into the training\n"
    "        # batch; uid/traj_uid survive the same way). pop() returns the\n"
    "        # per-row list (one dict per env, len == batch_size) or None.\n"
    "        _appgen_env_kwargs = gen_batch.non_tensor_batch.pop('env_kwargs', None)\n"
    "        obs, infos = envs.reset(kwargs=_appgen_env_kwargs)\n"
    "        if _appgen_env_kwargs is not None:\n"
    "            _appgen_env_id = np.array(\n"
    "                [(_k.get('env_id') if isinstance(_k, dict) else None) for _k in _appgen_env_kwargs],\n"
    "                dtype=object,\n"
    "            )\n"
    "            _appgen_ued_category = np.array(\n"
    "                [str(_k.get('ued_category', '')) if isinstance(_k, dict) else '' for _k in _appgen_env_kwargs],\n"
    "                dtype=object,\n"
    "            )\n"
    "            _appgen_ued_warmup = np.array(\n"
    "                [bool(_k.get('ued_warmup', False)) if isinstance(_k, dict) else False for _k in _appgen_env_kwargs],\n"
    "                dtype=bool,\n"
    "            )\n"
    "            _appgen_ued_task_length = np.array(\n"
    "                [int(_k.get('ued_task_length', 0) or 0) if isinstance(_k, dict) else 0 for _k in _appgen_env_kwargs],\n"
    "                dtype=np.int32,\n"
    "            )\n"
    "            _appgen_score_only = np.array(\n"
    "                [bool(_k.get('score_only', False)) if isinstance(_k, dict) else False for _k in _appgen_env_kwargs],\n"
    "                dtype=bool,\n"
    "            )\n"
    "            _appgen_ued_mode = np.array(\n"
    "                [str(_k.get('mode', '')) if isinstance(_k, dict) else '' for _k in _appgen_env_kwargs],\n"
    "                dtype=object,\n"
    "            )\n"
    "            _appgen_task_id = np.array(\n"
    "                [(_k.get('task_id') if isinstance(_k, dict) else None) for _k in _appgen_env_kwargs],\n"
    "                dtype=object,\n"
    "            )\n"
    "            _appgen_ued_pad = np.array(\n"
    "                [bool(_k.get('ued_pad', False)) if isinstance(_k, dict) else False for _k in _appgen_env_kwargs],\n"
    "                dtype=bool,\n"
    "            )\n"
    "        else:\n"
    "            _appgen_env_id = None\n"
    "            _appgen_ued_category = None\n"
    "            _appgen_ued_warmup = None\n"
    "            _appgen_ued_task_length = None\n"
    "            _appgen_score_only = None"
    "\n"
    "            _appgen_ued_mode = None\n"
    "            _appgen_task_id = None\n"
    "            _appgen_ued_pad = None"
)

_apply(
    rollout_loop_py,
    P3A_ANCHOR,
    P3A_NEW,
    sentinel="_appgen_env_kwargs = gen_batch.non_tensor_batch.pop('env_kwargs', None)",
    label="P3a rollout_loop capture env_kwargs",
)

# (3b) attach beside uid/traj_uid (rollout_loop.py:358-359).
P3B_ANCHOR = (
    "            batch.non_tensor_batch['uid'] = uid_batch\n"
    "            batch.non_tensor_batch['traj_uid'] = traj_uid"
)

P3B_NEW = (
    P3B_ANCHOR
    + "\n"
    "            # UED: carry the level/task ids + PLR-perp/padding flags onto every\n"
    "            # step row so they reach the training batch (collate in\n"
    "            # gather_rollout_data, rollout_loop.py:281) for report()/masking.\n"
    "            if _appgen_env_id is not None:\n"
    "                batch.non_tensor_batch['env_id'] = _appgen_env_id\n"
    "                batch.non_tensor_batch['ued_category'] = _appgen_ued_category\n"
    "                batch.non_tensor_batch['ued_warmup'] = _appgen_ued_warmup\n"
    "                batch.non_tensor_batch['ued_task_length'] = _appgen_ued_task_length\n"
    "                batch.non_tensor_batch['score_only'] = _appgen_score_only\n"
    "                batch.non_tensor_batch['ued_mode'] = _appgen_ued_mode\n"
    "                batch.non_tensor_batch['task_id'] = _appgen_task_id\n"
    "                batch.non_tensor_batch['ued_pad'] = _appgen_ued_pad"
)

_apply(
    rollout_loop_py,
    P3B_ANCHOR,
    P3B_NEW,
    sentinel="batch.non_tensor_batch['env_id'] = _appgen_env_id",
    label="P3b rollout_loop attach env_id/score_only",
)

# Upgrade persistent B200 rollout trees that already have P3a/P3b but predate
# explicit curriculum-mode propagation.
P3_MODE_CAPTURE_ANCHOR = (
    "            _appgen_score_only = np.array(\n"
    "                [bool(_k.get('score_only', False)) if isinstance(_k, dict) else False for _k in _appgen_env_kwargs],\n"
    "                dtype=bool,\n"
    "            )"
)
P3_MODE_CAPTURE_NEW = (
    P3_MODE_CAPTURE_ANCHOR
    + "\n"
    "            _appgen_ued_mode = np.array(\n"
    "                [str(_k.get('mode', '')) if isinstance(_k, dict) else '' for _k in _appgen_env_kwargs],\n"
    "                dtype=object,\n"
    "            )"
)
_apply(
    rollout_loop_py,
    P3_MODE_CAPTURE_ANCHOR,
    P3_MODE_CAPTURE_NEW,
    sentinel="_appgen_ued_mode = np.array",
    label="P3b2 capture strict UED proposal mode",
)

P3_MODE_NONE_ANCHOR = (
    "            _appgen_score_only = None\n"
    "            _appgen_task_id = None"
)
P3_MODE_NONE_NEW = (
    "            _appgen_score_only = None\n"
    "            _appgen_ued_mode = None\n"
    "            _appgen_task_id = None"
)
_apply(
    rollout_loop_py,
    P3_MODE_NONE_ANCHOR,
    P3_MODE_NONE_NEW,
    sentinel="_appgen_ued_mode = None",
    label="P3b3 initialize absent UED proposal mode",
)

P3_MODE_ATTACH_ANCHOR = (
    "                batch.non_tensor_batch['score_only'] = _appgen_score_only"
)
P3_MODE_ATTACH_NEW = (
    P3_MODE_ATTACH_ANCHOR
    + "\n"
    "                batch.non_tensor_batch['ued_mode'] = _appgen_ued_mode"
)
_apply(
    rollout_loop_py,
    P3_MODE_ATTACH_ANCHOR,
    P3_MODE_ATTACH_NEW,
    sentinel="batch.non_tensor_batch['ued_mode'] = _appgen_ued_mode",
    label="P3b4 attach strict UED proposal mode",
)

# Category identity must travel with the selected row.  Looking it up from the
# mutable capacity-bounded teacher buffer after rollout has an eviction race.
# These exact upgrades also cover already-patched v27 rollout trees.
P3_CATEGORY_CAPTURE_ANCHOR = (
    "            _appgen_env_id = np.array(\n"
    "                [(_k.get('env_id') if isinstance(_k, dict) else None) for _k in _appgen_env_kwargs],\n"
    "                dtype=object,\n"
    "            )"
)
P3_CATEGORY_CAPTURE_NEW = (
    P3_CATEGORY_CAPTURE_ANCHOR
    + "\n"
    "            # P3-immutable-category-metadata-v1\n"
    "            _appgen_ued_category = np.array(\n"
    "                [str(_k.get('ued_category', '')) if isinstance(_k, dict) else '' for _k in _appgen_env_kwargs],\n"
    "                dtype=object,\n"
    "            )\n"
    "            _appgen_ued_warmup = np.array(\n"
    "                [bool(_k.get('ued_warmup', False)) if isinstance(_k, dict) else False for _k in _appgen_env_kwargs],\n"
    "                dtype=bool,\n"
    "            )"
)
_apply(
    rollout_loop_py,
    P3_CATEGORY_CAPTURE_ANCHOR,
    P3_CATEGORY_CAPTURE_NEW,
    sentinel="_appgen_ued_category = np.array",
    label="P3 capture immutable category/warmup metadata",
)

P3_CATEGORY_NONE_ANCHOR = "            _appgen_env_id = None"
P3_CATEGORY_NONE_NEW = (
    P3_CATEGORY_NONE_ANCHOR
    + "\n"
    "            # P3-immutable-category-none-v1\n"
    "            _appgen_ued_category = None\n"
    "            _appgen_ued_warmup = None"
)
_apply(
    rollout_loop_py,
    P3_CATEGORY_NONE_ANCHOR,
    P3_CATEGORY_NONE_NEW,
    sentinel="_appgen_ued_category = None",
    label="P3 initialize absent category/warmup metadata",
)

P3_CATEGORY_ATTACH_ANCHOR = (
    "                batch.non_tensor_batch['env_id'] = _appgen_env_id"
)
P3_CATEGORY_ATTACH_NEW = (
    P3_CATEGORY_ATTACH_ANCHOR
    + "\n"
    "                # P3-immutable-category-attach-v1\n"
    "                batch.non_tensor_batch['ued_category'] = _appgen_ued_category\n"
    "                batch.non_tensor_batch['ued_warmup'] = _appgen_ued_warmup"
)
_apply(
    rollout_loop_py,
    P3_CATEGORY_ATTACH_ANCHOR,
    P3_CATEGORY_ATTACH_NEW,
    sentinel="batch.non_tensor_batch['ued_category'] = _appgen_ued_category",
    label="P3 attach immutable category/warmup metadata",
)

P3_TASK_LENGTH_CAPTURE_ANCHOR = (
    "            _appgen_ued_warmup = np.array(\n"
    "                [bool(_k.get('ued_warmup', False)) if isinstance(_k, dict) else False for _k in _appgen_env_kwargs],\n"
    "                dtype=bool,\n"
    "            )"
)
P3_TASK_LENGTH_CAPTURE_NEW = (
    P3_TASK_LENGTH_CAPTURE_ANCHOR
    + "\n"
    "            # P3-immutable-task-length-v1\n"
    "            _appgen_ued_task_length = np.array(\n"
    "                [int(_k.get('ued_task_length', 0) or 0) if isinstance(_k, dict) else 0 for _k in _appgen_env_kwargs],\n"
    "                dtype=np.int32,\n"
    "            )"
)
_apply(
    rollout_loop_py,
    P3_TASK_LENGTH_CAPTURE_ANCHOR,
    P3_TASK_LENGTH_CAPTURE_NEW,
    sentinel="_appgen_ued_task_length = np.array",
    label="P3 capture immutable task-length metadata",
)

P3_TASK_LENGTH_NONE_ANCHOR = "            _appgen_ued_warmup = None"
P3_TASK_LENGTH_NONE_NEW = (
    P3_TASK_LENGTH_NONE_ANCHOR
    + "\n"
    "            # P3-immutable-task-length-none-v1\n"
    "            _appgen_ued_task_length = None"
)
_apply(
    rollout_loop_py,
    P3_TASK_LENGTH_NONE_ANCHOR,
    P3_TASK_LENGTH_NONE_NEW,
    sentinel="_appgen_ued_task_length = None",
    label="P3 initialize absent task-length metadata",
)

P3_TASK_LENGTH_ATTACH_ANCHOR = (
    "                batch.non_tensor_batch['ued_warmup'] = _appgen_ued_warmup"
)
P3_TASK_LENGTH_ATTACH_NEW = (
    P3_TASK_LENGTH_ATTACH_ANCHOR
    + "\n"
    "                # P3-immutable-task-length-attach-v1\n"
    "                batch.non_tensor_batch['ued_task_length'] = _appgen_ued_task_length"
)
_apply(
    rollout_loop_py,
    P3_TASK_LENGTH_ATTACH_ANCHOR,
    P3_TASK_LENGTH_ATTACH_NEW,
    sentinel="batch.non_tensor_batch['ued_task_length'] = _appgen_ued_task_length",
    label="P3 attach immutable task-length metadata",
)

# (3c) Preserve simulator-verified progress components on every active step so
# UED reporting and smoke gates can distinguish real support from tiny scalar
# noise. gather_rollout_data already removes rows with active_masks=False.
P3C_ANCHOR = (
    "            batch.non_tensor_batch['rewards'] = torch_to_numpy(rewards, is_object=True)\n"
    "            batch.non_tensor_batch['active_masks'] = torch_to_numpy(active_masks, is_object=True)\n"
    "            \n"
    "            # Update episode lengths for active environments"
)

P3C_NEW = (
    "            batch.non_tensor_batch['rewards'] = torch_to_numpy(rewards, is_object=True)\n"
    "            batch.non_tensor_batch['active_masks'] = torch_to_numpy(active_masks, is_object=True)\n"
    "            _appgen_component_keys = (\n"
    "                'app_entry', 'target_reach', 'complete', 'complete_correct',\n"
    "                'wrong_complete', 'target_reached_no_complete', 'final_page_match',\n"
    "                'stateful_same_page', 'progress_potential', 'process', 'outcome', 'terminate',\n"
    "                'verified_progress', 'route_progress', 'n_steps',\n"
    "            )\n"
    "            for _appgen_ck in _appgen_component_keys:\n"
    "                batch.non_tensor_batch[_appgen_ck] = np.asarray(\n"
    "                    [float(info.get(_appgen_ck, 0.0) or 0.0) for info in infos],\n"
    "                    dtype=np.float32,\n"
    "                )\n"
    "            \n"
    "            # Update episode lengths for active environments"
)

_apply(
    rollout_loop_py,
    P3C_ANCHOR,
    P3C_NEW,
    sentinel="_appgen_component_keys = (",
    label="P3c rollout_loop attach verified progress components",
)

# Existing staged rollout loops can carry the pre-v31 component tuple.  Add the
# state-task guard before later active-row compaction upgrades match it.
P3C_STATEFUL_SAME_PAGE_ANCHOR = (
    "                'wrong_complete', 'target_reached_no_complete', 'final_page_match',\n"
    "                'progress_potential', 'process', 'outcome', 'terminate',\n"
)
P3C_STATEFUL_SAME_PAGE_NEW = (
    "                'wrong_complete', 'target_reached_no_complete', 'final_page_match',\n"
    "                'stateful_same_page', 'progress_potential', 'process', 'outcome', 'terminate',\n"
)
_apply(
    rollout_loop_py,
    P3C_STATEFUL_SAME_PAGE_ANCHOR,
    P3C_STATEFUL_SAME_PAGE_NEW,
    sentinel="'stateful_same_page', 'progress_potential',",
    label="P3c propagate same-page state-task guard",
)

# Existing staged rollout loops can already contain the component propagation
# tuple.  Add route_progress before later active-row compaction upgrades match
# that tuple, while keeping the patch idempotent for fresh trees.
P3C_ROUTE_PROGRESS_ANCHOR = (
    "                'verified_progress', 'n_steps',\n"
)
P3C_ROUTE_PROGRESS_NEW = (
    "                'verified_progress', 'route_progress', 'n_steps',\n"
)
_apply(
    rollout_loop_py,
    P3C_ROUTE_PROGRESS_ANCHOR,
    P3C_ROUTE_PROGRESS_NEW,
    sentinel="'verified_progress', 'route_progress', 'n_steps',",
    label="P3c propagate verified route progress",
)


# (3d) AppGen's per-task budget can exceed verl's outer env.max_steps. The
# stock loop then exits while trajectories are still active, before delta-mode
# dense rewards receive their terminal timeout correction. Finalize only those
# active AppGen slots and add the correction to both episode_rewards and the
# existing final active step row (truncation is not a new policy action).
P3D_ANCHOR = (
    "        success: Dict[str, np.ndarray] = envs.success_evaluator("
)
P3D_NEW = (
    "        # AppGen-external-truncation-finalizer-v1\n"
    "        if np.logical_not(is_done).any() and hasattr(envs, 'finalize_truncated'):\n"
    "            from verl_integration.mobilegui.truncation import apply_external_truncation\n"
    "            is_done = apply_external_truncation(\n"
    "                envs=envs,\n"
    "                is_done=is_done,\n"
    "                total_batch_list=total_batch_list,\n"
    "                total_infos=total_infos,\n"
    "                episode_rewards=episode_rewards,\n"
    "            )\n"
    "        \n"
    + P3D_ANCHOR
)

_apply(
    rollout_loop_py,
    P3D_ANCHOR,
    P3D_NEW,
    sentinel="AppGen-external-truncation-finalizer-v1",
    label="P3d rollout_loop finalize externally truncated AppGen trajectories",
)


# ── Patch 5: GiGPO episode statistics — one vote per trajectory ───────────
core_gigpo_py = gigpo_dir / "core_gigpo.py"
P5_ANCHOR = (
    "    episode_advantages = episode_norm_reward(token_level_rewards, response_mask, index, traj_index, epsilon, remove_std)"
)
P5_NEW = (
    "    # AppGen: normalize over unique (task uid, trajectory uid) pairs.\n"
    "    # Counting every step row length-weights long trajectories.\n"
    "    episode_advantages = episode_norm_reward(\n"
    "        token_level_rewards, response_mask, index, traj_index, epsilon,\n"
    "        remove_std, compute_mean_std_cross_steps=False,\n"
    "    )"
)

_apply(
    core_gigpo_py,
    P5_ANCHOR,
    P5_NEW,
    sentinel="remove_std, compute_mean_std_cross_steps=False,",
    label="P5 GiGPO unique-trajectory episode normalization",
)

P5B_EPISODE_STATS_ANCHOR = (
    "        for i in range(bsz):\n"
    "            if (index[i], traj_index[i]) in seen_pairs:"
)
P5B_EPISODE_STATS_NEW = (
    "        for i in range(bsz):\n"
    "            # AppGen-adjust-pad-v2: copied padding rows have zero response mask.\n"
    "            if response_mask[i].sum().item() == 0:\n"
    "                continue\n"
    "            if (index[i], traj_index[i]) in seen_pairs:"
)
_apply(
    core_gigpo_py,
    P5B_EPISODE_STATS_ANCHOR,
    P5B_EPISODE_STATS_NEW,
    sentinel="AppGen-adjust-pad-v2: copied padding rows have zero response mask.",
    label="P5b exclude copied padding from episode statistics",
)

P5C_EPISODE_APPLY_ANCHOR = (
    "        for i in range(bsz):\n"
    "            if remove_std:\n"
    "                scores[i] = scores[i] - id2mean[index[i]]"
)
P5C_EPISODE_APPLY_NEW = (
    "        for i in range(bsz):\n"
    "            if response_mask[i].sum().item() == 0:\n"
    "                scores[i] = 0\n"
    "                continue\n"
    "            if remove_std:\n"
    "                scores[i] = scores[i] - id2mean[index[i]]"
)
_apply(
    core_gigpo_py,
    P5C_EPISODE_APPLY_ANCHOR,
    P5C_EPISODE_APPLY_NEW,
    sentinel="scores[i] = 0\n                continue\n            if remove_std:",
    label="P5c zero copied padding episode advantages",
)

P5D_STEP_STATS_ANCHOR = (
    "        for i in range(bsz):\n"
    "            id2score[index[i]].append(scores[i])"
)
P5D_STEP_STATS_NEW = (
    "        for i in range(bsz):\n"
    "            # AppGen-step-adjust-pad-v2\n"
    "            if response_mask[i].sum().item() == 0:\n"
    "                continue\n"
    "            id2score[index[i]].append(scores[i])"
)
_apply(
    core_gigpo_py,
    P5D_STEP_STATS_ANCHOR,
    P5D_STEP_STATS_NEW,
    sentinel="AppGen-step-adjust-pad-v2",
    label="P5d exclude copied padding from step statistics",
)

P5E_STEP_APPLY_ANCHOR = (
    "        for i in range(bsz):\n"
    "            if remove_std:\n"
    "                scores[i] = scores[i] - id2mean[index[i]]\n"
    "            else:\n"
    "                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)\n"
    "        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask"
)
P5E_STEP_APPLY_NEW = (
    "        # AppGen-step-adjust-pad-v2-apply\n"
    "        for i in range(bsz):\n"
    "            if response_mask[i].sum().item() == 0:\n"
    "                scores[i] = 0\n"
    "                continue\n"
    "            if remove_std:\n"
    "                scores[i] = scores[i] - id2mean[index[i]]\n"
    "            else:\n"
    "                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)\n"
    "        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask"
)
_apply(
    core_gigpo_py,
    P5E_STEP_APPLY_ANCHOR,
    P5E_STEP_APPLY_NEW,
    sentinel="AppGen-step-adjust-pad-v2-apply",
    label="P5e zero copied padding step advantages",
)

# ── Patch 4: rollout_loop.py — inject the mobile_use SYSTEM PROMPT per step ──
# THE fatal train!=eval bug (found by the exhaustive eval-parity re-audit):
# preprocess_single_sample built chat=[{user}] only (rollout_loop.py:90-93), so
# apply_chat_template emitted Qwen2.5-VL's bare default system "You are a helpful
# assistant." WITHOUT the "# Tools / <tools>{mobile_use ...}</tools>" body. The
# SFT checkpoint was conditioned on that schema as a SYSTEM message EVERY turn
# (sft_train_qwen25_thinktag.yaml:32,59 `--system "$SYS"`) and eval reproduces it
# (eval/eval_appgen.py:493). Without it the policy runs fully off-distribution ->
# emits malformed/empty actions -> the success-triggering tool_call never fires
# -> 0/96. We prepend a byte-identical system turn so the assembled chat ==
# eval's [{system},{user}] on BOTH the vLLM generation AND the actor/ref log-prob
# recompute path (they share the tokenized prompt built here). The chat
# construction runs EVERY step (rollout_loop.py:332-335 loop), so all ~12-18
# turns get the system prompt, matching eval which prepends it every step.

# (4a) module-level cached loader of the system-prompt text (byte-verbatim, like
#      eval's Path.read_text()). Path via MOBILE_SYSTEM_PROMPT_PATH env, default
#      the COPYed repo prompt (Dockerfile.verl `COPY prompts/`).
P4A_ANCHOR = (
    "from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto\n"
    "\n"
    "class TrajectoryCollector:"
)

P4A_NEW = (
    "from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto\n"
    "import os as _appgen_os\n"
    "\n"
    "_APPGEN_SYS_CACHE = {}\n"
    "def _appgen_mobile_system_prompt():\n"
    '    """mobile_use system prompt (byte-identical to SFT+eval) prepended to\n'
    "    every verl rollout chat so the SFT policy stays on-distribution. Path via\n"
    "    MOBILE_SYSTEM_PROMPT_PATH (default the COPYed repo prompt). Cached;\n"
    "    returns '' if absent -> caller falls back to the old user-only chat.\"\"\"\n"
    "    _p = _appgen_os.environ.get(\n"
    "        'MOBILE_SYSTEM_PROMPT_PATH',\n"
    "        '/opt/verl-agent/prompts/system_prompt_qwen25_mobile_abs.txt',\n"
    "    )\n"
    "    if _p not in _APPGEN_SYS_CACHE:\n"
    "        try:\n"
    "            with open(_p, 'r') as _f:\n"
    "                _APPGEN_SYS_CACHE[_p] = _f.read()\n"
    "        except Exception:\n"
    "            _APPGEN_SYS_CACHE[_p] = ''\n"
    "    return _APPGEN_SYS_CACHE[_p]\n"
    "\n"
    "def _appgen_transcript_format():\n"
    "    return (_appgen_os.environ.get('APPGEN_TRANSCRIPT_FORMAT') or\n"
    "            _appgen_os.environ.get('MT_RL_TRANSCRIPT_FORMAT') or\n"
    "            'inline_history').strip().lower().replace('-', '_')\n"
    "\n"
    "def _appgen_use_multiturn_transcript():\n"
    "    return _appgen_transcript_format() in ('multi_turn', 'multiturn', 'messages', 'transcript')\n"
    "\n"
    "def _appgen_obj_array(items):\n"
    "    arr = np.empty(len(items), dtype=object)\n"
    "    for i, item in enumerate(items):\n"
    "        arr[i] = item\n"
    "    return arr\n"
    "\n"
    "def _appgen_prev_user_content(text):\n"
    "    return '** Screen Info **'\n"
    "\n"
    "def _appgen_truncate_action(text):\n"
    "    import re as _appgen_re\n"
    "    text = text if isinstance(text, str) else ''\n"
    "    m = _appgen_re.search(r'<tool_call>.*?</tool_call>', text, _appgen_re.DOTALL)\n"
    "    if not m:\n"
    "        return text\n"
    "    prefix = text[:m.start()]\n"
    "    think = _appgen_re.search(r'(<think>.*?</think>)', prefix, _appgen_re.DOTALL)\n"
    "    return ((think.group(1) + '\\n\\n') if think else '') + m.group(0)\n"
    "\n"
    "def _appgen_looks_like_raw_chat_repr(text):\n"
    "    text = text.lstrip()\n"
    "    return text.startswith(('[{', \"[{'\", '[{\"')) and 'role' in text[:500]\n"
    "\n"
    "def _appgen_prompt_to_string(prompt, chat=None, tokenizer=None, processor=None):\n"
    "    \"\"\"Return the single prompt string HF tokenizers require.\n"
    "\n"
    "    Some processor/tokenizer versions return a single-item list/array from\n"
    "    apply_chat_template(tokenize=False). Passing that container into\n"
    "    tokenizer(...) crashes later with `TextEncodeInput must be Union[...]`.\n"
    "    If an older guard already converted a raw chat object to its Python repr,\n"
    "    rebuild from the still-in-scope `chat` instead of training on repr text.\n"
    "    \"\"\"\n"
    "    obj = prompt\n"
    "    try:\n"
    "        if isinstance(obj, np.ndarray):\n"
    "            obj = obj.tolist()\n"
    "        while isinstance(obj, (list, tuple)) and len(obj) == 1:\n"
    "            obj = obj[0]\n"
    "            if isinstance(obj, np.ndarray):\n"
    "                obj = obj.tolist()\n"
    "    except Exception:\n"
    "        obj = prompt\n"
    "    if isinstance(obj, str) and not _appgen_looks_like_raw_chat_repr(obj):\n"
    "        return str(obj)\n"
    "\n"
    "    src_chat = chat if chat is not None else obj\n"
    "    for templater in (processor, tokenizer):\n"
    "        if templater is None or not hasattr(templater, 'apply_chat_template'):\n"
    "            continue\n"
    "        try:\n"
    "            rendered = templater.apply_chat_template(\n"
    "                src_chat,\n"
    "                add_generation_prompt=True,\n"
    "                tokenize=False,\n"
    "            )\n"
    "            if rendered is obj:\n"
    "                continue\n"
    "            try:\n"
    "                if isinstance(rendered, np.ndarray):\n"
    "                    rendered = rendered.tolist()\n"
    "                while isinstance(rendered, (list, tuple)) and len(rendered) == 1:\n"
    "                    rendered = rendered[0]\n"
    "            except Exception:\n"
    "                pass\n"
    "            if isinstance(rendered, str):\n"
    "                return rendered\n"
    "        except Exception:\n"
    "            pass\n"
    "\n"
    "    if isinstance(obj, str):\n"
    "        return obj\n"
    "    if not getattr(_appgen_mobile_system_prompt, '_bad_prompt_logged', False):\n"
    "        _appgen_mobile_system_prompt._bad_prompt_logged = True\n"
    "        print('[patch_verl_agent] P4 prompt type guard: last-resort string conversion type=' + repr(type(prompt)) + ' value_head=' + repr(str(prompt)[:200]))\n"
    "    return str(obj)\n"
    "\n"
    "class TrajectoryCollector:"
)

_apply(
    rollout_loop_py,
    P4A_ANCHOR,
    P4A_NEW,
    sentinel="_appgen_mobile_system_prompt",
    label="P4a rollout_loop system-prompt loader",
)

# (4a-supplement) If the Docker image already had an OLDER P4a (sentinel
# _appgen_mobile_system_prompt present) that didn't define the newer helper
# functions (_appgen_use_multiturn_transcript, _appgen_obj_array, etc.),
# insert them before class TrajectoryCollector: so P4c can call them.
_P4A_SUPP_FUNCS = (
    "def _appgen_transcript_format():\n"
    "    return (_appgen_os.environ.get('APPGEN_TRANSCRIPT_FORMAT') or\n"
    "            _appgen_os.environ.get('MT_RL_TRANSCRIPT_FORMAT') or\n"
    "            'inline_history').strip().lower().replace('-', '_')\n"
    "\n"
    "def _appgen_use_multiturn_transcript():\n"
    "    return _appgen_transcript_format() in ('multi_turn', 'multiturn', 'messages', 'transcript')\n"
    "\n"
    "def _appgen_obj_array(items):\n"
    "    arr = np.empty(len(items), dtype=object)\n"
    "    for i, item in enumerate(items):\n"
    "        arr[i] = item\n"
    "    return arr\n"
    "\n"
    "def _appgen_prev_user_content(text):\n"
    "    return '** Screen Info **'\n"
    "\n"
    "def _appgen_truncate_action(text):\n"
    "    import re as _appgen_re\n"
    "    text = text if isinstance(text, str) else ''\n"
    "    m = _appgen_re.search(r'<tool_call>.*?</tool_call>', text, _appgen_re.DOTALL)\n"
    "    if not m:\n"
    "        return text\n"
    "    prefix = text[:m.start()]\n"
    "    think = _appgen_re.search(r'(<think>.*?</think>)', prefix, _appgen_re.DOTALL)\n"
    "    return ((think.group(1) + '\\n\\n') if think else '') + m.group(0)\n"
    "\n"
    "def _appgen_looks_like_raw_chat_repr(text):\n"
    "    text = text.lstrip()\n"
    "    return text.startswith(('[{', \"[{'\", '[{\"')) and 'role' in text[:500]\n"
    "\n"
    "def _appgen_prompt_to_string(prompt, chat=None, tokenizer=None, processor=None):\n"
    "    obj = prompt\n"
    "    try:\n"
    "        if isinstance(obj, np.ndarray):\n"
    "            obj = obj.tolist()\n"
    "        while isinstance(obj, (list, tuple)) and len(obj) == 1:\n"
    "            obj = obj[0]\n"
    "            if isinstance(obj, np.ndarray):\n"
    "                obj = obj.tolist()\n"
    "    except Exception:\n"
    "        obj = prompt\n"
    "    if isinstance(obj, str) and not _appgen_looks_like_raw_chat_repr(obj):\n"
    "        return obj\n"
    "    src_chat = chat if chat is not None else obj\n"
    "    for templater in (processor, tokenizer):\n"
    "        if templater is None or not hasattr(templater, 'apply_chat_template'):\n"
    "            continue\n"
    "        try:\n"
    "            rendered = templater.apply_chat_template(src_chat, add_generation_prompt=True, tokenize=False)\n"
    "            if isinstance(rendered, np.ndarray):\n"
    "                rendered = rendered.tolist()\n"
    "            while isinstance(rendered, (list, tuple)) and len(rendered) == 1:\n"
    "                rendered = rendered[0]\n"
    "            if isinstance(rendered, str):\n"
    "                return rendered\n"
    "        except Exception:\n"
    "            pass\n"
    "    if isinstance(obj, str):\n"
    "        return obj\n"
    "    if not getattr(_appgen_mobile_system_prompt, '_bad_prompt_logged', False):\n"
    "        _appgen_mobile_system_prompt._bad_prompt_logged = True\n"
    "        print('[patch_verl_agent] P4 prompt type guard: last-resort string conversion type=' + repr(type(prompt)) + ' value_head=' + repr(str(prompt)[:200]))\n"
    "    return str(obj)\n"
    "\n"
)

_rl_src = rollout_loop_py.read_text()
if "_appgen_use_multiturn_transcript" not in _rl_src or "_appgen_prompt_to_string" not in _rl_src:
    _supp_anchor = "class TrajectoryCollector:"
    if _supp_anchor in _rl_src:
        # Also ensure import os is available (old P4a may not have it)
        _os_import = "import os as _appgen_os\n\n"
        _insert = ""
        if "_appgen_os" not in _rl_src:
            _insert += _os_import
        _insert += _P4A_SUPP_FUNCS
        rollout_loop_py.write_text(_rl_src.replace(_supp_anchor, _insert + _supp_anchor, 1))
        print("[patch_verl_agent] P4a-supp: inserted missing helper functions "
              "(_appgen_use_multiturn_transcript/_appgen_prompt_to_string et al.)")
    else:
        print("[patch_verl_agent] P4a-supp: TrajectoryCollector anchor not found; skipping")
else:
    print("[patch_verl_agent] P4a-supp: helper functions already defined")

# (4b) prepend the system turn in the per-step chat construction (rollout_loop.py:90-93).
P4B_ANCHOR = (
    "        chat = np.array([{\n"
    '            "content": obs_content,\n'
    '            "role": "user",\n'
    "        }])"
)

P4B_NEW = (
    "        _appgen_sys = _appgen_mobile_system_prompt()\n"
    "        _appgen_histories = obs.get('chat_history', None)\n"
    "        _appgen_history = []\n"
    "        if _appgen_histories is not None:\n"
    "            _appgen_history = _appgen_histories[item] or []\n"
    "            try:\n"
    "                _appgen_hn = int(getattr(self.config.env, 'history_length', 25) or 0)\n"
    "            except Exception:\n"
    "                _appgen_hn = 25\n"
    "            if _appgen_hn > 0:\n"
    "                _appgen_history = list(_appgen_history)[-2 * _appgen_hn:]\n"
    "        _appgen_chat = []\n"
    "        if _appgen_sys:\n"
    "            _appgen_chat.append({'content': _appgen_sys, 'role': 'system'})\n"
    "        _appgen_chat.extend(list(_appgen_history))\n"
    "        _appgen_chat.append({'content': obs_content, 'role': 'user'})\n"
    "        if _appgen_sys:\n"
    "            chat = list(_appgen_chat)\n"
    "            # one-time structural confirmation (grep log ~5min after launch,\n"
    "            # no need to wait for the full ~29min warmup iteration).\n"
    "            if not getattr(_appgen_mobile_system_prompt, '_logged', False):\n"
    "                _appgen_mobile_system_prompt._logged = True\n"
    "                print('[patch_verl_agent] P4 system-prompt INJECTED -> roles=' + str([c['role'] for c in chat]) + ' sys_len=' + str(len(_appgen_sys)) + ' hist_turns=' + str(len(_appgen_history)) + ' sys_head=' + repr(_appgen_sys[:48]) + ' user_head=' + repr(obs_content[:48]))\n"
    "        else:\n"
    "            # LOUD warning: empty system prompt (file missing / path wrong) ->\n"
    "            # falls back to the OLD user-only chat = the 0-success bug. Surface\n"
    "            # it immediately instead of silently re-shipping the broken run.\n"
    "            if not getattr(_appgen_mobile_system_prompt, '_warned', False):\n"
    "                _appgen_mobile_system_prompt._warned = True\n"
    "                print('[patch_verl_agent] P4 WARNING: system prompt EMPTY (MOBILE_SYSTEM_PROMPT_PATH missing?) -> user-only chat = OFF-DISTRIBUTION, expect 0 success!')\n"
    "            chat = list(_appgen_chat)"
)

_apply(
    rollout_loop_py,
    P4B_ANCHOR,
    P4B_NEW,
    sentinel="_appgen_sys = _appgen_mobile_system_prompt()",
    label="P4b rollout_loop prepend system turn",
)

# (4b-raw-prompt) P4b intentionally converts the per-step chat from the original
# numpy object array to a plain Python list so the system/history/user turns stay
# structurally intact. Older rollout_loop.py still serializes raw_prompt with
# `chat.tolist()`, which crashes once chat is already a list. Keep numpy support
# but accept the patched list representation.
P4B_RAW_PROMPT_ANCHOR = (
    "        row_dict['raw_prompt'] = chat.tolist()"
)

P4B_RAW_PROMPT_NEW = (
    "        _appgen_raw_prompt_chat = chat\n"
    "        if hasattr(_appgen_raw_prompt_chat, 'tolist'):\n"
    "            row_dict['raw_prompt'] = _appgen_raw_prompt_chat.tolist()\n"
    "        elif isinstance(_appgen_raw_prompt_chat, (list, tuple)):\n"
    "            row_dict['raw_prompt'] = list(_appgen_raw_prompt_chat)\n"
    "        else:\n"
    "            row_dict['raw_prompt'] = _appgen_raw_prompt_chat"
)

_apply(
    rollout_loop_py,
    P4B_RAW_PROMPT_ANCHOR,
    P4B_RAW_PROMPT_NEW,
    sentinel="_appgen_raw_prompt_chat = chat",
    label="P4b-raw-prompt rollout_loop raw_prompt list compatibility",
)

# (4b-extra) Some tokenizer/processor versions treat numpy/object chat inputs as
# batched conversations and return a non-string prompt. ``preprocess_single_sample``
# must pass a single string into ``tokenize_and_postprocess_data``; unwrap the
# common single-item container case and fail loudly otherwise instead of surfacing
# the opaque tokenizers ``TextEncodeInput`` TypeError after hours of rollout.
P4B_GUARD_ANCHOR = (
    "        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,"
)

P4B_GUARD_NEW = (
    "        if type(prompt_with_chat_template) is not str:\n"
    "            prompt_with_chat_template = _appgen_prompt_to_string(\n"
    "                prompt_with_chat_template,\n"
    "                chat=chat,\n"
    "                tokenizer=self.tokenizer,\n"
    "                processor=getattr(self, 'processor', None),\n"
    "            )\n"
    "        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,"
)

_apply(
    rollout_loop_py,
    P4B_GUARD_ANCHOR,
    P4B_GUARD_NEW,
    sentinel="        if type(prompt_with_chat_template) is not str:\n            prompt_with_chat_template = _appgen_prompt_to_string(",
    label="P4b-extra rollout_loop prompt type guard",
)

# (4b-extra1b) Upgrade older images whose guard used isinstance(..., str).
# numpy.str_ passes isinstance(x, str) but fast tokenizers may still reject it,
# so normalize any non-exact built-in str.
P4B_GUARD_TYPE_ANCHOR = (
    "        if not isinstance(prompt_with_chat_template, str):\n"
)

P4B_GUARD_TYPE_NEW = (
    "        if type(prompt_with_chat_template) is not str:\n"
)

_apply(
    rollout_loop_py,
    P4B_GUARD_TYPE_ANCHOR,
    P4B_GUARD_TYPE_NEW,
    sentinel="        if type(prompt_with_chat_template) is not str:\n",
    label="P4b-extra1b rollout_loop exact-str prompt guard",
)

# (4b-extra2) Upgrade path for images that were already patched by an older
# P4b-extra guard: that guard's sentinel makes P4B_GUARD skip, so add a final
# normalization right before tokenization. This is deliberately a second
# sentinel so a ConfigMap-only patch can repair an already-patched image.
P4B_HARDEN_ANCHOR = (
    "        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,"
)

P4B_HARDEN_NEW = (
    "        prompt_with_chat_template = _appgen_prompt_to_string(\n"
    "            prompt_with_chat_template,\n"
    "            chat=chat,\n"
    "            tokenizer=self.tokenizer,\n"
    "            processor=getattr(self, 'processor', None),\n"
    "        )\n"
    "        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,"
)

_apply(
    rollout_loop_py,
    P4B_HARDEN_ANCHOR,
    P4B_HARDEN_NEW,
    sentinel="\n        prompt_with_chat_template = _appgen_prompt_to_string(\n            prompt_with_chat_template,\n            chat=chat,\n",
    label="P4b-extra2 rollout_loop final prompt string hardening",
)

P4B_DEDUPE_ANCHOR = (
    "        if type(prompt_with_chat_template) is not str:\n"
    "            prompt_with_chat_template = _appgen_prompt_to_string(\n"
    "                prompt_with_chat_template,\n"
    "                chat=chat,\n"
    "                tokenizer=self.tokenizer,\n"
    "                processor=getattr(self, 'processor', None),\n"
    "            )\n"
    "        prompt_with_chat_template = _appgen_prompt_to_string(\n"
    "            prompt_with_chat_template,\n"
    "            chat=chat,\n"
    "            tokenizer=self.tokenizer,\n"
    "            processor=getattr(self, 'processor', None),\n"
    "        )"
)
P4B_DEDUPE_NEW = (
    "        # P4b-single-final-string-normalization-v2\n"
    "        prompt_with_chat_template = _appgen_prompt_to_string(\n"
    "            prompt_with_chat_template,\n"
    "            chat=chat,\n"
    "            tokenizer=self.tokenizer,\n"
    "            processor=getattr(self, 'processor', None),\n"
    "        )"
)

_apply(
    rollout_loop_py,
    P4B_DEDUPE_ANCHOR,
    P4B_DEDUPE_NEW,
    sentinel="P4b-single-final-string-normalization-v2",
    label="P4b-extra3 dedupe prompt string normalization",
)

# (4c) keep real user/assistant transcript history across rollout steps.
P4C1_ANCHOR = (
    "        tool_callings = np.zeros(batch_size, dtype=np.float32)\n"
    "        # Trajectory collection loop"
)

P4C1_NEW = (
    "        tool_callings = np.zeros(batch_size, dtype=np.float32)\n"
    "        _appgen_chat_history = ([[] for _ in range(batch_size)]\n"
    "                                if _appgen_use_multiturn_transcript() else None)\n"
    "        # Trajectory collection loop"
)

_apply(
    rollout_loop_py,
    P4C1_ANCHOR,
    P4C1_NEW,
    sentinel="_appgen_chat_history = ([[] for _ in range(batch_size)]",
    label="P4c1 rollout_loop init transcript history",
)

P4C2_ANCHOR = (
    "            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)"
)

P4C2_NEW = (
    "            if _appgen_chat_history is not None:\n"
    "                obs['chat_history'] = _appgen_obj_array(_appgen_chat_history)\n"
    "            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)"
)

_apply(
    rollout_loop_py,
    P4C2_ANCHOR,
    P4C2_NEW,
    sentinel="obs['chat_history'] = _appgen_obj_array(_appgen_chat_history)",
    label="P4c2 rollout_loop inject transcript history",
)

P4C3_ANCHOR = (
    "            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)\n"
    "            \n"
    "            next_obs, rewards, dones, infos = envs.step(text_actions)"
)

P4C3_NEW = (
    "            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)\n"
    "            if _appgen_chat_history is not None:\n"
    "                _appgen_obs_texts = obs.get('text', None)\n"
    "                for _i in range(batch_size):\n"
    "                    if bool(active_masks[_i]):\n"
    "                        _txt = _appgen_obs_texts[_i] if _appgen_obs_texts is not None else ''\n"
    "                        _appgen_chat_history[_i].append({\n"
    "                            'role': 'user',\n"
    "                            'content': _appgen_prev_user_content(_txt),\n"
    "                        })\n"
    "                        _appgen_chat_history[_i].append({\n"
    "                            'role': 'assistant',\n"
    "                            'content': _appgen_truncate_action(text_actions[_i]),\n"
    "                        })\n"
    "            \n"
    "            next_obs, rewards, dones, infos = envs.step(text_actions)"
)

_apply(
    rollout_loop_py,
    P4C3_ANCHOR,
    P4C3_NEW,
    sentinel="'content': _appgen_truncate_action(text_actions[_i])",
    label="P4c3 rollout_loop append transcript turns",
)


# (4d) Generate only for trajectories that are still active.  Upstream's
# vanilla loop keeps the original batch width until the longest trajectory
# finishes: ``active_masks`` gates rewards/storage, but the already-finished
# rows still pass through preprocess_batch -> vLLM on every later turn.  This
# is especially expensive for AppGen because each row has a ~4k-token VLM
# prompt and task horizons vary widely.
#
# The compaction is deliberately runtime-only:
#   * task/uid/traj_uid/group membership is selected by the same indices;
#   * envs.step still receives one action per persistent env slot (finished
#     slots get an ignored empty action; AppGen's worker already no-ops them);
#   * rewards/info/trajectory rows are gathered only for those active indices;
#   * every completed trajectory still contributes exactly once to its GRPO
#     group, and UED score-only/replay metadata is unchanged.
# Therefore the episode-level GRPO/UED objective is identical; only needless
# model forwards after an episode has terminated are removed.
P4D0_ANCHOR = (
    "        _appgen_chat_history = ([[] for _ in range(batch_size)]\n"
    "                                if _appgen_use_multiturn_transcript() else None)\n"
    "        # Trajectory collection loop"
)

P4D0_NEW = (
    "        _appgen_chat_history = ([[] for _ in range(batch_size)]\n"
    "                                if _appgen_use_multiturn_transcript() else None)\n"
    "        # P4d-active-trajectory-counters-v1\n"
    "        _appgen_dense_rollout_rows = 0\n"
    "        _appgen_active_rollout_rows = 0\n"
    "        # Trajectory collection loop"
)

_apply(
    rollout_loop_py,
    P4D0_ANCHOR,
    P4D0_NEW,
    sentinel="P4d-active-trajectory-counters-v1",
    label="P4d0 initialize active-only rollout counters",
)

P4D1_ANCHOR = (
    "            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)\n"
    "\n"
    "            batch_keys_to_pop = [\"input_ids\", \"attention_mask\", \"position_ids\"]"
)

P4D1_NEW = (
    "            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)\n"
    "\n"
    "            # P4d-active-index-compaction-v1: preprocessing remains full-width\n"
    "            # for observation compatibility, but expensive model generation is\n"
    "            # restricted to unfinished persistent env slots.\n"
    "            _appgen_active_indices = np.flatnonzero(active_masks)\n"
    "            if _appgen_active_indices.size == 0:\n"
    "                break\n"
    "            _appgen_dense_rollout_rows += int(batch_size)\n"
    "            _appgen_active_rollout_rows += int(_appgen_active_indices.size)\n"
    "            batch = batch.select_idxs(_appgen_active_indices.tolist())\n"
    "\n"
    "            batch_keys_to_pop = [\"input_ids\", \"attention_mask\", \"position_ids\"]"
)

_apply(
    rollout_loop_py,
    P4D1_ANCHOR,
    P4D1_NEW,
    sentinel="P4d-active-index-compaction-v1",
    label="P4d1 compact generation batch to active trajectories",
)

P4D2_ANCHOR = (
    "            batch.non_tensor_batch['uid'] = uid_batch\n"
    "            batch.non_tensor_batch['traj_uid'] = traj_uid\n"
    "            # UED: carry the level/task ids + PLR-perp/padding flags onto every\n"
    "            # step row so they reach the training batch (collate in\n"
    "            # gather_rollout_data, rollout_loop.py:281) for report()/masking.\n"
    "            if _appgen_env_id is not None:\n"
    "                batch.non_tensor_batch['env_id'] = _appgen_env_id\n"
    "                batch.non_tensor_batch['ued_category'] = _appgen_ued_category\n"
    "                batch.non_tensor_batch['ued_warmup'] = _appgen_ued_warmup\n"
    "                batch.non_tensor_batch['ued_task_length'] = _appgen_ued_task_length\n"
    "                batch.non_tensor_batch['score_only'] = _appgen_score_only\n"
    "                batch.non_tensor_batch['ued_mode'] = _appgen_ued_mode\n"
    "                batch.non_tensor_batch['task_id'] = _appgen_task_id\n"
    "                batch.non_tensor_batch['ued_pad'] = _appgen_ued_pad"
)

P4D2_NEW = (
    "            # P4d-active-metadata-compaction-v1\n"
    "            batch.non_tensor_batch['uid'] = uid_batch[_appgen_active_indices]\n"
    "            batch.non_tensor_batch['traj_uid'] = traj_uid[_appgen_active_indices]\n"
    "            # UED: carry the level/task ids + PLR-perp/padding flags onto every\n"
    "            # active step row so GRPO groups and UED reporting stay unchanged.\n"
    "            if _appgen_env_id is not None:\n"
    "                batch.non_tensor_batch['env_id'] = _appgen_env_id[_appgen_active_indices]\n"
    "                batch.non_tensor_batch['ued_category'] = _appgen_ued_category[_appgen_active_indices]\n"
    "                batch.non_tensor_batch['ued_warmup'] = _appgen_ued_warmup[_appgen_active_indices]\n"
    "                batch.non_tensor_batch['ued_task_length'] = _appgen_ued_task_length[_appgen_active_indices]\n"
    "                batch.non_tensor_batch['score_only'] = _appgen_score_only[_appgen_active_indices]\n"
    "                batch.non_tensor_batch['ued_mode'] = _appgen_ued_mode[_appgen_active_indices]\n"
    "                batch.non_tensor_batch['task_id'] = _appgen_task_id[_appgen_active_indices]\n"
    "                batch.non_tensor_batch['ued_pad'] = _appgen_ued_pad[_appgen_active_indices]"
)

_apply(
    rollout_loop_py,
    P4D2_ANCHOR,
    P4D2_NEW,
    sentinel="P4d-active-metadata-compaction-v1",
    label="P4d2 preserve uid and UED metadata on active rows",
)

# Upgrade a staged v27 tree whose active compaction already replaced the P3
# full-width attach site before immutable category metadata was introduced.
P4D2_CATEGORY_ANCHOR = (
    "                batch.non_tensor_batch['env_id'] = _appgen_env_id[_appgen_active_indices]"
)
P4D2_CATEGORY_NEW = (
    P4D2_CATEGORY_ANCHOR
    + "\n"
    "                # P4d-active-category-metadata-v1\n"
    "                batch.non_tensor_batch['ued_category'] = _appgen_ued_category[_appgen_active_indices]\n"
    "                batch.non_tensor_batch['ued_warmup'] = _appgen_ued_warmup[_appgen_active_indices]"
)
_apply(
    rollout_loop_py,
    P4D2_CATEGORY_ANCHOR,
    P4D2_CATEGORY_NEW,
    sentinel="batch.non_tensor_batch['ued_category'] = _appgen_ued_category[_appgen_active_indices]",
    label="P4d2 attach category/warmup metadata on active rows",
)

P4D2_TASK_LENGTH_ANCHOR = (
    "                batch.non_tensor_batch['ued_warmup'] = _appgen_ued_warmup[_appgen_active_indices]"
)
P4D2_TASK_LENGTH_NEW = (
    P4D2_TASK_LENGTH_ANCHOR
    + "\n"
    "                # P4d-active-task-length-v1\n"
    "                batch.non_tensor_batch['ued_task_length'] = _appgen_ued_task_length[_appgen_active_indices]"
)
_apply(
    rollout_loop_py,
    P4D2_TASK_LENGTH_ANCHOR,
    P4D2_TASK_LENGTH_NEW,
    sentinel="batch.non_tensor_batch['ued_task_length'] = _appgen_ued_task_length[_appgen_active_indices]",
    label="P4d2 attach task-length metadata on active rows",
)

# The live v26 base already contains the active-compaction sentinel, so the
# all-at-once P4D2 replacement above is intentionally idempotent and skips it.
# P3's later compatibility upgrade can then attach category metadata at the
# old full-width env-id site.  Once ``batch`` has been compacted this is a row
# identity violation: env/category/warmup must use the exact same active
# indices as uid, traj_uid, task length, mode, and padding.  Upgrade that
# staged layout explicitly instead of weakening the fail-closed source test.
P4D2_STAGED_CATEGORY_ANCHOR = (
    "            # P4d-active-metadata-compaction-v1\n"
    "            batch.non_tensor_batch['uid'] = uid_batch[_appgen_active_indices]\n"
    "            batch.non_tensor_batch['traj_uid'] = traj_uid[_appgen_active_indices]\n"
    "            # UED: carry the level/task ids + PLR-perp/padding flags onto every\n"
    "            # active step row so GRPO groups and UED reporting stay unchanged.\n"
    "            if _appgen_env_id is not None:\n"
    "                batch.non_tensor_batch['env_id'] = _appgen_env_id\n"
    "                # P3-immutable-category-attach-v1\n"
    "                batch.non_tensor_batch['ued_category'] = _appgen_ued_category\n"
    "                batch.non_tensor_batch['ued_warmup'] = _appgen_ued_warmup"
)
P4D2_STAGED_CATEGORY_NEW = (
    "            # P4d-active-metadata-compaction-v1\n"
    "            # P4d-active-category-metadata-v2\n"
    "            batch.non_tensor_batch['uid'] = uid_batch[_appgen_active_indices]\n"
    "            batch.non_tensor_batch['traj_uid'] = traj_uid[_appgen_active_indices]\n"
    "            # UED: carry the level/task ids + PLR-perp/padding flags onto every\n"
    "            # active step row so GRPO groups and UED reporting stay unchanged.\n"
    "            if _appgen_env_id is not None:\n"
    "                batch.non_tensor_batch['env_id'] = _appgen_env_id[_appgen_active_indices]\n"
    "                # P3-immutable-category-attach-v1\n"
    "                batch.non_tensor_batch['ued_category'] = _appgen_ued_category[_appgen_active_indices]\n"
    "                batch.non_tensor_batch['ued_warmup'] = _appgen_ued_warmup[_appgen_active_indices]"
)
_apply(
    rollout_loop_py,
    P4D2_STAGED_CATEGORY_ANCHOR,
    P4D2_STAGED_CATEGORY_NEW,
    sentinel="batch.non_tensor_batch['ued_category'] = _appgen_ued_category[_appgen_active_indices]",
    label="P4d2 upgrade staged env/category/warmup active-row identity",
)

P4D3_ANCHOR = (
    "            text_actions = self.tokenizer.batch_decode(batch.batch['responses'], skip_special_tokens=True)\n"
    "            if _appgen_chat_history is not None:"
)

P4D3_NEW = (
    "            # P4d-active-action-scatter-v1: env workers are persistent and\n"
    "            # still require a full-width action list. Finished AppGen slots\n"
    "            # ignore the empty placeholder in _sync_step.\n"
    "            _appgen_active_text_actions = self.tokenizer.batch_decode(\n"
    "                batch.batch['responses'], skip_special_tokens=True\n"
    "            )\n"
    "            text_actions = np.full(batch_size, '', dtype=object)\n"
    "            text_actions[_appgen_active_indices] = np.asarray(\n"
    "                _appgen_active_text_actions, dtype=object\n"
    "            )\n"
    "            if _appgen_chat_history is not None:"
)

_apply(
    rollout_loop_py,
    P4D3_ANCHOR,
    P4D3_NEW,
    sentinel="P4d-active-action-scatter-v1",
    label="P4d3 scatter active VLM actions to persistent env slots",
)

P4D4_ANCHOR = (
    "            if 'is_action_valid' in infos[0]:\n"
    "                batch.non_tensor_batch['is_action_valid'] = np.array([info['is_action_valid'] for info in infos], dtype=bool)\n"
    "            else:\n"
    "                batch.non_tensor_batch['is_action_valid'] = np.ones(batch_size, dtype=bool)\n"
    "\n"
    "            if 'tool_calling' in infos[0]:\n"
    "                tool_callings[active_masks] += np.array([info['tool_calling'] for info in infos], dtype=np.float32)[active_masks]\n"
    "            # Create reward tensor, only assign rewards for active environments\n"
    "            # episode_rewards += torch_to_numpy(rewards) * torch_to_numpy(active_masks)\n"
    "            episode_rewards[active_masks] += torch_to_numpy(rewards)[active_masks]\n"
    "            episode_lengths[active_masks] += 1\n"
    "\n"
    "            assert len(rewards) == batch_size, f\"env should return rewards for all environments, got {len(rewards)} rewards for {batch_size} environments\"\n"
    "            batch.non_tensor_batch['rewards'] = torch_to_numpy(rewards, is_object=True)\n"
    "            batch.non_tensor_batch['active_masks'] = torch_to_numpy(active_masks, is_object=True)\n"
    "            _appgen_component_keys = (\n"
    "                'app_entry', 'target_reach', 'complete', 'complete_correct',\n"
    "                'wrong_complete', 'target_reached_no_complete', 'final_page_match',\n"
    "                'stateful_same_page', 'progress_potential', 'process', 'outcome', 'terminate',\n"
    "                'verified_progress', 'route_progress', 'n_steps',\n"
    "            )\n"
    "            for _appgen_ck in _appgen_component_keys:\n"
    "                batch.non_tensor_batch[_appgen_ck] = np.asarray(\n"
    "                    [float(info.get(_appgen_ck, 0.0) or 0.0) for info in infos],\n"
    "                    dtype=np.float32,\n"
    "                )"
)

P4D4_NEW = (
    "            # P4d-active-info-compaction-v1\n"
    "            _appgen_active_infos = [infos[int(_i)] for _i in _appgen_active_indices]\n"
    "            if 'is_action_valid' in _appgen_active_infos[0]:\n"
    "                batch.non_tensor_batch['is_action_valid'] = np.array(\n"
    "                    [info['is_action_valid'] for info in _appgen_active_infos],\n"
    "                    dtype=bool,\n"
    "                )\n"
    "            else:\n"
    "                batch.non_tensor_batch['is_action_valid'] = np.ones(\n"
    "                    _appgen_active_indices.size, dtype=bool\n"
    "                )\n"
    "\n"
    "            if 'tool_calling' in _appgen_active_infos[0]:\n"
    "                tool_callings[_appgen_active_indices] += np.array(\n"
    "                    [info.get('tool_calling', 0.0) for info in _appgen_active_infos],\n"
    "                    dtype=np.float32,\n"
    "                )\n"
    "            # Create reward tensors only for rows that were active at the\n"
    "            # beginning of this turn.\n"
    "            episode_rewards[active_masks] += torch_to_numpy(rewards)[active_masks]\n"
    "            episode_lengths[active_masks] += 1\n"
    "\n"
    "            assert len(rewards) == batch_size, f\"env should return rewards for all environments, got {len(rewards)} rewards for {batch_size} environments\"\n"
    "            batch.non_tensor_batch['rewards'] = torch_to_numpy(\n"
    "                rewards, is_object=True\n"
    "            )[_appgen_active_indices]\n"
    "            batch.non_tensor_batch['active_masks'] = np.ones(\n"
    "                _appgen_active_indices.size, dtype=bool\n"
    "            )\n"
    "            _appgen_component_keys = (\n"
    "                'app_entry', 'target_reach', 'complete', 'complete_correct',\n"
    "                'wrong_complete', 'target_reached_no_complete', 'final_page_match',\n"
    "                'stateful_same_page', 'progress_potential', 'process', 'outcome', 'terminate',\n"
    "                'verified_progress', 'route_progress', 'n_steps',\n"
    "            )\n"
    "            for _appgen_ck in _appgen_component_keys:\n"
    "                batch.non_tensor_batch[_appgen_ck] = np.asarray(\n"
    "                    [float(info.get(_appgen_ck, 0.0) or 0.0)\n"
    "                     for info in _appgen_active_infos],\n"
    "                    dtype=np.float32,\n"
    "                )"
)

_apply(
    rollout_loop_py,
    P4D4_ANCHOR,
    P4D4_NEW,
    sentinel="P4d-active-info-compaction-v1",
    label="P4d4 gather rewards and progress only for active rows",
)

P4D5_ANCHOR = (
    "            for i in range(batch_size):\n"
    "                total_batch_list[i].append(batch_list[i])\n"
    "                total_infos[i].append(infos[i])"
)

P4D5_NEW = (
    "            # P4d-active-trajectory-append-v1: batch_list is compact, so\n"
    "            # scatter each active row back to its persistent trajectory.\n"
    "            for _appgen_local_i, _appgen_global_i in enumerate(_appgen_active_indices):\n"
    "                _appgen_global_i = int(_appgen_global_i)\n"
    "                total_batch_list[_appgen_global_i].append(batch_list[_appgen_local_i])\n"
    "                total_infos[_appgen_global_i].append(infos[_appgen_global_i])"
)

_apply(
    rollout_loop_py,
    P4D5_ANCHOR,
    P4D5_NEW,
    sentinel="P4d-active-trajectory-append-v1",
    label="P4d5 scatter compact step rows back to trajectories",
)

P4D6_ANCHOR = (
    "        # AppGen-external-truncation-finalizer-v1"
)

P4D6_NEW = (
    "        # P4d-active-compaction-metrics-v1\n"
    "        _appgen_saved_rows = max(\n"
    "            0, _appgen_dense_rollout_rows - _appgen_active_rollout_rows\n"
    "        )\n"
    "        _appgen_saved_frac = (\n"
    "            float(_appgen_saved_rows) / float(_appgen_dense_rollout_rows)\n"
    "            if _appgen_dense_rollout_rows else 0.0\n"
    "        )\n"
    "        print(\n"
    "            '[patch_verl_agent] active-only rollout rows: '\n"
    "            f'{_appgen_active_rollout_rows}/{_appgen_dense_rollout_rows} '\n"
    "            f'(skipped={_appgen_saved_rows}, frac={_appgen_saved_frac:.3f})'\n"
    "        )\n"
    "\n"
    "        # AppGen-external-truncation-finalizer-v1"
)

_apply(
    rollout_loop_py,
    P4D6_ANCHOR,
    P4D6_NEW,
    sentinel="P4d-active-compaction-metrics-v1",
    label="P4d6 report removed post-termination generation rows",
)

_p4d_source = rollout_loop_py.read_text()
_p4d_required = (
    "P4d-active-trajectory-counters-v1",
    "P4d-active-index-compaction-v1",
    "P4d-active-metadata-compaction-v1",
    "P4d-active-action-scatter-v1",
    "P4d-active-info-compaction-v1",
    "P4d-active-trajectory-append-v1",
    "P4d-active-compaction-metrics-v1",
)
_p4d_missing = [sentinel for sentinel in _p4d_required
                 if sentinel not in _p4d_source]
if _p4d_missing:
    print(f"[patch_verl_agent] FATAL: incomplete P4d active-compaction patch: "
          f"{_p4d_missing}")
    raise SystemExit(1)


# ── Patch 6: match Qwen-VL SFT's frozen visual tower in GRPO ──────────────
# The Qwen3-VL SFT seed was trained with
# ``--freeze_parameters_regex '^(model\.)?visual\.'``.  Freezing after the
# Qwen2.5-VL seed likewise records freeze_vit/freeze_aligner and freezes the
# complete visual root (including its merger).
# actor is constructed but before FSDP/AdamW preserves that trainable-parameter
# contract. FSDP1 with use_orig_params=False cannot flatten frozen and trainable
# parameters into the same handle, so the complete visual root is also added as
# its own auto-wrap unit. This keeps visual parameters sharded (rather than
# replicated/ignored) while isolating them from the trainable language handles.
verl_workers_dir = _pkg_dir("verl.workers")
if verl_workers_dir is None:
    print("[patch_verl_agent] FATAL: could not import verl.workers for P6 visual freeze")
    raise SystemExit(1)

fsdp_workers_py = verl_workers_dir / "fsdp_workers.py"

P6A_ANCHOR = (
    "        torch.distributed.barrier()\n"
    "\n"
    "        if self.rank == 0:\n"
    "            print_model_size(actor_module)"
)

P6A_NEW = (
    "        # AppGen-Qwen3VL-visual-freeze-v1\n"
    "        _appgen_visual_module = None\n"
    "        if role == 'actor' and getattr(actor_model_config, 'model_type', None) in ('qwen3_vl', 'qwen2_5_vl', 'qwen2_5_vl_text'):\n"
    "            _appgen_model = getattr(actor_module, 'model', None)\n"
    "            _appgen_visual_module = getattr(_appgen_model, 'visual', None)\n"
    "            if _appgen_visual_module is None:\n"
    "                _appgen_visual_module = getattr(actor_module, 'visual', None)\n"
    "            if _appgen_visual_module is None:\n"
    "                raise RuntimeError('Qwen-VL actor has no model.visual/visual module; refusing unfrozen GRPO')\n"
    "            for _appgen_param in _appgen_visual_module.parameters():\n"
    "                _appgen_param.requires_grad_(False)\n"
    "            _appgen_visual_param_ids = {id(_p) for _p in _appgen_visual_module.parameters()}\n"
    "            _appgen_visual_total = sum(_p.numel() for _p in _appgen_visual_module.parameters())\n"
    "            _appgen_visual_trainable = sum(\n"
    "                _p.numel() for _p in _appgen_visual_module.parameters() if _p.requires_grad\n"
    "            )\n"
    "            _appgen_language_total = sum(\n"
    "                _p.numel() for _p in actor_module.parameters()\n"
    "                if id(_p) not in _appgen_visual_param_ids\n"
    "            )\n"
    "            _appgen_language_trainable = sum(\n"
    "                _p.numel() for _p in actor_module.parameters()\n"
    "                if id(_p) not in _appgen_visual_param_ids and _p.requires_grad\n"
    "            )\n"
    "            if _appgen_visual_total <= 0 or _appgen_visual_trainable != 0:\n"
    "                raise RuntimeError(\n"
    "                    'Qwen-VL visual freeze invariant failed: '\n"
    "                    f'total={_appgen_visual_total} trainable={_appgen_visual_trainable}'\n"
    "                )\n"
    "            if _appgen_language_trainable <= 0:\n"
    "                raise RuntimeError('Qwen-VL visual freeze left no trainable language parameters')\n"
    "            if self.rank == 0:\n"
    "                print(\n"
    "                    '[patch_verl_agent] P6 Qwen-VL pre-FSDP parameter contract: '\n"
    "                    f'visual_total={_appgen_visual_total} '\n"
    "                    f'visual_trainable={_appgen_visual_trainable} '\n"
    "                    f'language_total={_appgen_language_total} '\n"
    "                    f'language_trainable={_appgen_language_trainable}'\n"
    "                )\n"
    "\n"
    + P6A_ANCHOR
)

_apply(
    fsdp_workers_py,
    P6A_ANCHOR,
    P6A_NEW,
    sentinel="AppGen-Qwen3VL-visual-freeze-v1",
    label="P6a fsdp_workers freeze Qwen3-VL visual tower",
)

# Upgrade already-patched workers: the Qwen2.5-VL checkpoint's raw config says
# qwen2_5_vl, but the runtime AutoConfig used by this verl/transformers stack
# exposes qwen2_5_vl_text. Without this exact value, P6a silently skips H200.
P6A_Q3_ONLY_ANCHOR = (
    "        if role == 'actor' and getattr(actor_model_config, 'model_type', None) "
    "== 'qwen3_vl':\n"
)
P6A_Q25_TEXT_ANCHOR = (
    "        if role == 'actor' and getattr(actor_model_config, 'model_type', None) "
    "in ('qwen3_vl', 'qwen2_5_vl'):\n"
)
P6A_Q25_TEXT_NEW = (
    "        if role == 'actor' and getattr(actor_model_config, 'model_type', None) "
    "in ('qwen3_vl', 'qwen2_5_vl', 'qwen2_5_vl_text'):\n"
)

_apply(
    fsdp_workers_py,
    P6A_Q3_ONLY_ANCHOR,
    P6A_Q25_TEXT_NEW,
    sentinel="in ('qwen3_vl', 'qwen2_5_vl', 'qwen2_5_vl_text'):",
    label="P6a2 upgrade qwen3-only visual freeze model types",
)

_apply(
    fsdp_workers_py,
    P6A_Q25_TEXT_ANCHOR,
    P6A_Q25_TEXT_NEW,
    sentinel="in ('qwen3_vl', 'qwen2_5_vl', 'qwen2_5_vl_text'):",
    label="P6a2 include runtime qwen2_5_vl_text model type",
)

P6B_ANCHOR = (
    "        auto_wrap_policy = get_fsdp_wrap_policy(module=actor_module, config=fsdp_config.get(\"wrap_policy\", None), is_lora=self.config.model.get('lora_rank', 0) > 0)\n"
    "\n"
    "        if self._is_rollout and self.config.rollout.name == \"hf\":"
)

P6B_NEW = (
    "        auto_wrap_policy = get_fsdp_wrap_policy(module=actor_module, config=fsdp_config.get(\"wrap_policy\", None), is_lora=self.config.model.get('lora_rank', 0) > 0)\n"
    "\n"
    "        # AppGen-Qwen3VL-visual-wrap-isolation-v1\n"
    "        if _appgen_visual_module is not None:\n"
    "            from functools import partial as _appgen_partial\n"
    "            from torch.distributed.fsdp.wrap import _or_policy as _appgen_or_policy\n"
    "            from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy as _appgen_lambda_auto_wrap_policy\n"
    "\n"
    "            _appgen_visual_wrap_policy = _appgen_partial(\n"
    "                _appgen_lambda_auto_wrap_policy,\n"
    "                lambda_fn=lambda module: module is _appgen_visual_module,\n"
    "            )\n"
    "            if auto_wrap_policy is None:\n"
    "                auto_wrap_policy = _appgen_visual_wrap_policy\n"
    "            else:\n"
    "                auto_wrap_policy = _appgen_partial(\n"
    "                    _appgen_or_policy,\n"
    "                    policies=[auto_wrap_policy, _appgen_visual_wrap_policy],\n"
    "                )\n"
    "            if self.rank == 0:\n"
    "                print('[patch_verl_agent] P6 visual root isolated as its own FSDP unit')\n"
    "\n"
    "        if self._is_rollout and self.config.rollout.name == \"hf\":"
)

_apply(
    fsdp_workers_py,
    P6B_ANCHOR,
    P6B_NEW,
    sentinel="AppGen-Qwen3VL-visual-wrap-isolation-v1",
    label="P6b fsdp_workers isolate frozen visual FSDP unit",
)

P6C_ANCHOR = (
    "            actor_optimizer = optim.AdamW(\n"
    "                actor_module_fsdp.parameters(),\n"
    "                lr=optim_config.lr,"
)

P6C_NEW = (
    "            # AppGen-trainable-only-optimizer-v1\n"
    "            _appgen_all_optimizer_params = list(actor_module_fsdp.parameters())\n"
    "            _appgen_optimizer_params = [\n"
    "                _p for _p in _appgen_all_optimizer_params if _p.requires_grad\n"
    "            ]\n"
    "            if not _appgen_optimizer_params:\n"
    "                raise RuntimeError('actor has no trainable parameters for AdamW')\n"
    "            if _appgen_visual_module is not None and len(_appgen_optimizer_params) == len(_appgen_all_optimizer_params):\n"
    "                raise RuntimeError('Qwen-VL visual freeze did not exclude any FSDP parameter from AdamW')\n"
    "            if self.rank == 0:\n"
    "                print(\n"
    "                    '[patch_verl_agent] P6 AdamW trainable-only contract: '\n"
    "                    f'trainable_tensors={len(_appgen_optimizer_params)} '\n"
    "                    f'frozen_tensors_excluded={len(_appgen_all_optimizer_params) - len(_appgen_optimizer_params)}'\n"
    "                )\n"
    "            actor_optimizer = optim.AdamW(\n"
    "                _appgen_optimizer_params,\n"
    "                lr=optim_config.lr,"
)

_apply(
    fsdp_workers_py,
    P6C_ANCHOR,
    P6C_NEW,
    sentinel="AppGen-trainable-only-optimizer-v1",
    label="P6c fsdp_workers filter frozen params from AdamW",
)

_p6_source = fsdp_workers_py.read_text()
_p6_required = (
    "AppGen-Qwen3VL-visual-freeze-v1",
    "in ('qwen3_vl', 'qwen2_5_vl', 'qwen2_5_vl_text'):",
    "AppGen-Qwen3VL-visual-wrap-isolation-v1",
    "AppGen-trainable-only-optimizer-v1",
)
_p6_missing = [sentinel for sentinel in _p6_required if sentinel not in _p6_source]
if _p6_missing:
    print(f"[patch_verl_agent] FATAL: incomplete P6 visual-freeze patch: {_p6_missing}")
    raise SystemExit(1)


# ── Patch 7: keep Torch rendezvous ports outside Ray's ephemeral workers ───
# WorkerHelper's bind-to-port-0 check closes the socket before
# init_process_group. Ray prestarts many Python workers and repeatedly wins that
# race, binding the selected port as its gRPC server. Allocate each worker group
# from a dedicated, configurable low range instead.
verl_base_dir = _pkg_dir("verl.single_controller.base")
if verl_base_dir is None:
    print("[patch_verl_agent] FATAL: could not import verl.single_controller.base for P7")
    raise SystemExit(1)

worker_base_py = verl_base_dir / "worker.py"
P7_ANCHOR = (
    "        if rank == 0:\n"
    "            master_addr, master_port = self.get_availale_master_addr_port()"
)
P7_NEW = (
    "        if rank == 0:\n"
    "            # AppGen-dedicated-master-port-range-v1\n"
    "            import zlib as _appgen_zlib\n"
    "            master_addr = self._get_node_ip()\n"
    "            _appgen_port_base = int(os.environ.get('VERL_MASTER_PORT_BASE', '29500'))\n"
    "            _appgen_port_span = int(os.environ.get('VERL_MASTER_PORT_SPAN', '1000'))\n"
    "            if _appgen_port_span <= 0:\n"
    "                raise RuntimeError('VERL_MASTER_PORT_SPAN must be positive')\n"
    "            _appgen_start = (\n"
    "                _appgen_zlib.crc32(register_center_name.encode('utf-8')) + os.getpid()\n"
    "            ) % _appgen_port_span\n"
    "            master_port = None\n"
    "            for _appgen_offset in range(_appgen_port_span):\n"
    "                _appgen_candidate = _appgen_port_base + (\n"
    "                    (_appgen_start + _appgen_offset) % _appgen_port_span\n"
    "                )\n"
    "                try:\n"
    "                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _appgen_sock:\n"
    "                        _appgen_sock.bind(('', _appgen_candidate))\n"
    "                    master_port = str(_appgen_candidate)\n"
    "                    break\n"
    "                except OSError:\n"
    "                    continue\n"
    "            if master_port is None:\n"
    "                raise RuntimeError(\n"
    "                    f'no free Torch rendezvous port in '"
    "                    f'[{_appgen_port_base}, {_appgen_port_base + _appgen_port_span})'\n"
    "                )\n"
    "            print(\n"
    "                '[patch_verl_agent] P7 Torch rendezvous: '\n"
    "                f'group={register_center_name} addr={master_addr} port={master_port}'\n"
    "            )"
)

_apply(
    worker_base_py,
    P7_ANCHOR,
    P7_NEW,
    sentinel="AppGen-dedicated-master-port-range-v1",
    label="P7 allocate Torch rendezvous outside Ray ephemeral range",
)

if "AppGen-dedicated-master-port-range-v1" not in worker_base_py.read_text():
    print("[patch_verl_agent] FATAL: incomplete P7 rendezvous-port patch")
    raise SystemExit(1)


# ── Patch 8: bounded per-trajectory async rollout for v27 ────────────────
# Pinned VERL already has four AsyncvLLMServer instances for 8 GPUs / TP=2,
# but GiGPO's multi-turn collector still calls the synchronous WorkerGroup API
# and AsyncActorRolloutRefWorker.generate_sequences deliberately raises.  Add a
# raw-token endpoint (preserving the existing AppGen prompt/MM preprocessing),
# route AppGen async mode through the repo-owned bounded state machine, and
# bracket every rollout with wake/sleep so actor weights remain fixed for the
# complete 256-trajectory batch and refresh only between PPO iterations.
vllm_async_server_py = verl_vllm_rollout_dir / "vllm_async_server.py"

# vLLM 0.11's V1 Executor.execute_model always forwards the ``non_block``
# keyword, including when it is False.  The pinned VERL external-Ray adapter
# predates that API argument, so the first real request otherwise kills the
# EngineCore with a TypeError.  This arm uses one in-flight model batch per
# replica; retain the existing blocking ray.get semantics and fail explicitly
# if a future config ever requests true non-blocking execution.
P8X_RPC_ANCHOR = (
    "    def collective_rpc(\n"
    "        self,\n"
    "        method: Union[str, Callable],\n"
    "        timeout: Optional[float] = None,\n"
    "        args: Tuple = (),\n"
    "        kwargs: Optional[Dict[str, Any]] = None,\n"
    "    ) -> List[Any]:\n"
    "        # TODO(wuxibin): support ray compiled graph"
)
P8X_RPC_NEW = (
    "    def collective_rpc(\n"
    "        self,\n"
    "        method: Union[str, Callable],\n"
    "        timeout: Optional[float] = None,\n"
    "        args: Tuple = (),\n"
    "        kwargs: Optional[Dict[str, Any]] = None,\n"
    "        non_block: bool = False,\n"
    "    ) -> List[Any]:\n"
    "        # AppGen-vllm-v1-non-block-signature-v28\n"
    "        if non_block:\n"
    "            raise RuntimeError(\n"
    "                'ExternalRayDistributedExecutor does not support true non_block execution'\n"
    "            )\n"
    "        # TODO(wuxibin): support ray compiled graph"
)
_apply(
    vllm_async_server_py,
    P8X_RPC_ANCHOR,
    P8X_RPC_NEW,
    sentinel="AppGen-vllm-v1-non-block-signature-v28",
    label="P8x align external-Ray collective_rpc with vLLM 0.11",
)

P8A_ENGINE_ANCHOR = (
    "            max_num_batched_tokens=max_num_batched_tokens,\n"
    "            enable_chunked_prefill=config.enable_chunked_prefill,"
)
P8A_ENGINE_NEW = (
    "            max_num_batched_tokens=max_num_batched_tokens,\n"
    "            # AppGen-bounded-async-engine-cap-v27: one TP=2 replica may\n"
    "            # host at most 64 active sequences; four replicas cap the\n"
    "            # audited rollout at 256 without changing TP.\n"
    "            max_num_seqs=self._appgen_max_num_seqs,\n"
    "            # AppGen-async-vllm-zero-swap-v1: avoid 4 GiB/GPU host swap.\n"
    "            swap_space=0,\n"
    "            # AppGen-vllm-disable-cascade-attn-v1: avoid the H200 shared-prefix\n"
    "            # mixed prefill/decode cascade path that produced CUDA error 700.\n"
    "            disable_cascade_attn=True,\n"
    "            enable_chunked_prefill=config.enable_chunked_prefill,"
)
_apply(
    vllm_async_server_py,
    P8A_ENGINE_ANCHOR,
    P8A_ENGINE_NEW,
    sentinel="AppGen-bounded-async-engine-cap-v27",
    label="P8a cap each async TP=2 vLLM replica",
)

# Upgrade a runtime that was already patched by the pre-zero-swap P8a. Clean
# runtimes already contain the sentinel above, so this becomes an idempotent
# no-op there.
P8A2_ENGINE_ANCHOR = (
    "            max_num_seqs=self._appgen_max_num_seqs,\n"
    "            enable_chunked_prefill=config.enable_chunked_prefill,"
)
P8A2_ENGINE_NEW = (
    "            max_num_seqs=self._appgen_max_num_seqs,\n"
    "            # AppGen-async-vllm-zero-swap-v1: avoid 4 GiB/GPU host swap.\n"
    "            swap_space=0,\n"
    "            enable_chunked_prefill=config.enable_chunked_prefill,"
)
_apply(
    vllm_async_server_py,
    P8A2_ENGINE_ANCHOR,
    P8A2_ENGINE_NEW,
    sentinel="AppGen-async-vllm-zero-swap-v1",
    label="P8a2 disable unused async vLLM host swap",
)

# Upgrade runtimes that already carry the bounded-cap and zero-swap patches.
# This must be a direct AsyncEngineArgs kwarg because the deployed async server
# does not consume config.engine_kwargs.vllm.
P8A3_ENGINE_ANCHOR = (
    "            swap_space=0,\n"
    "            enable_chunked_prefill=config.enable_chunked_prefill,"
)
P8A3_ENGINE_NEW = (
    "            swap_space=0,\n"
    "            # AppGen-vllm-disable-cascade-attn-v1: avoid the H200 shared-prefix\n"
    "            # mixed prefill/decode cascade path that produced CUDA error 700.\n"
    "            disable_cascade_attn=True,\n"
    "            enable_chunked_prefill=config.enable_chunked_prefill,"
)
_apply(
    vllm_async_server_py,
    P8A3_ENGINE_ANCHOR,
    P8A3_ENGINE_NEW,
    sentinel="AppGen-vllm-disable-cascade-attn-v1",
    label="P8a3 disable unstable H200 vLLM cascade attention",
)


P8B_DEFAULTS_ANCHOR = (
    "        print(f\"override_generation_config: {kwargs}\")\n"
    "\n"
    "        engine_args = AsyncEngineArgs("
)
P8B_DEFAULTS_NEW = (
    "        print(f\"override_generation_config: {kwargs}\")\n"
    "        # AppGen-raw-token-sampling-contract-v27\n"
    "        self._appgen_sampling_defaults = dict(kwargs)\n"
    "        self._appgen_sampling_defaults['detokenize'] = False\n"
    "        self._appgen_max_num_seqs = int(config.get('max_num_seqs', 64) or 64)\n"
    "        # AppGen-bounded-async-engine-cap-range-v35\n"
    "        if not 1 <= self._appgen_max_num_seqs <= 64:\n"
    "            raise RuntimeError(\n"
    "                f'AppGen requires 1<=max_num_seqs<=64 per TP replica, got {self._appgen_max_num_seqs}'\n"
    "            )\n"
    "        self._appgen_validation_sampling = {\n"
    "            'top_k': config.val_kwargs.top_k,\n"
    "            'top_p': config.val_kwargs.top_p,\n"
    "            'temperature': config.val_kwargs.temperature,\n"
    "            'n': 1,\n"
    "        }\n"
    "\n"
    "        engine_args = AsyncEngineArgs("
)
_apply(
    vllm_async_server_py,
    P8B_DEFAULTS_ANCHOR,
    P8B_DEFAULTS_NEW,
    sentinel="AppGen-raw-token-sampling-contract-v27",
    label="P8b preserve sync sampling semantics for raw async requests",
)

# Upgrade an already-patched v27 runtime. The original equality guard forced
# 64 sequences even when the host cgroup needed a smaller bounded scheduler.
# Batch preflight independently enforces per-server <= max_num_seqs, so the
# engine only rejects non-positive values and values above the audited ceiling.
P8B_CAP_RANGE_OLD = (
    "        self._appgen_max_num_seqs = int(config.get('max_num_seqs', 64) or 64)\n"
    "        if self._appgen_max_num_seqs != 64:\n"
    "            raise RuntimeError(\n"
    "                f'AppGen v27 requires max_num_seqs=64 per TP replica, got {self._appgen_max_num_seqs}'\n"
    "            )\n"
)
P8B_CAP_RANGE_NEW = (
    "        self._appgen_max_num_seqs = int(config.get('max_num_seqs', 64) or 64)\n"
    "        # AppGen-bounded-async-engine-cap-range-v35\n"
    "        if not 1 <= self._appgen_max_num_seqs <= 64:\n"
    "            raise RuntimeError(\n"
    "                f'AppGen requires 1<=max_num_seqs<=64 per TP replica, got {self._appgen_max_num_seqs}'\n"
    "            )\n"
)
_apply(
    vllm_async_server_py,
    P8B_CAP_RANGE_OLD,
    P8B_CAP_RANGE_NEW,
    sentinel="AppGen-bounded-async-engine-cap-range-v35",
    label="P8b-cap accept audited bounded async sequence caps",
)

# H200 defaults vLLM 0.11 to FlashAttention-3. A production rollout observed
# both ranks of one TP replica die in FA3's Hopper TMA path with CUDA error 700.
# The vLLM-supported FA2 fallback retains async execution, prefix caching, and
# CUDA graphs while removing that TMA kernel. Fail closed inside the Ray actor
# so a missing runtime-env propagation cannot silently select FA3 again.
P8B2_FA2_ANCHOR = "        engine_args = AsyncEngineArgs("
P8B2_FA2_NEW = (
    "        # AppGen-vllm-hopper-fa2-stability-v1\n"
    "        import os as _appgen_os\n"
    "        _appgen_fa_version = _appgen_os.environ.get('VLLM_FLASH_ATTN_VERSION')\n"
    "        if _appgen_fa_version != '2':\n"
    "            raise RuntimeError(\n"
    "                'AppGen H200 async rollout requires VLLM_FLASH_ATTN_VERSION=2; '\n"
    "                f'got {_appgen_fa_version!r}'\n"
    "            )\n"
    "        print('[patch_verl_agent] H200 async rollout pinned to vLLM FlashAttention-2')\n"
    "\n"
    "        engine_args = AsyncEngineArgs("
)
_apply(
    vllm_async_server_py,
    P8B2_FA2_ANCHOR,
    P8B2_FA2_NEW,
    sentinel="AppGen-vllm-hopper-fa2-stability-v1",
    label="P8b2 pin H200 async rollout to vLLM FlashAttention-2",
)

P8C_ENDPOINT_ANCHOR = (
    "    async def wake_up(self):\n"
    "        await self.engine.wake_up()"
)
P8C_ENDPOINT_NEW = (
    "    async def generate_tokenized(\n"
    "        self,\n"
    "        prompt_token_ids,\n"
    "        multi_modal_data,\n"
    "        do_sample=True,\n"
    "        validate=False,\n"
    "        request_id=None,\n"
    "    ):\n"
    "        \"\"\"AppGen-bounded-raw-token-endpoint-v27.\n"
    "\n"
    "        Accept exactly one already-tokenized, optionally multimodal prompt.\n"
    "        AsyncLLM dynamically batches concurrent actor calls internally; no\n"
    "        prompt is retokenized through the OpenAI chat server.\n"
    "        \"\"\"\n"
    "        if self.engine is None:\n"
    "            raise RuntimeError('async vLLM engine is not initialized')\n"
    "        if not request_id:\n"
    "            raise ValueError('generate_tokenized requires a unique request_id')\n"
    "        token_ids = [int(token) for token in prompt_token_ids]\n"
    "        if not token_ids:\n"
    "            raise ValueError('generate_tokenized received an empty prompt')\n"
    "\n"
    "        sampling = dict(self._appgen_sampling_defaults)\n"
    "        sampling.update({'n': 1, 'logprobs': 0, 'detokenize': False})\n"
    "        if not bool(do_sample):\n"
    "            sampling.update({\n"
    "                'best_of': 1, 'top_p': 1.0, 'top_k': -1,\n"
    "                'min_p': 0.0, 'temperature': 0, 'n': 1,\n"
    "            })\n"
    "        elif bool(validate):\n"
    "            sampling.update(self._appgen_validation_sampling)\n"
    "        params = SamplingParams(**sampling)\n"
    "        prompt = {'prompt_token_ids': token_ids}\n"
    "        if multi_modal_data is not None:\n"
    "            prompt['multi_modal_data'] = multi_modal_data\n"
    "\n"
    "        final_output = None\n"
    "        async for output in self.engine.generate(prompt, params, str(request_id)):\n"
    "            final_output = output\n"
    "        if final_output is None or not final_output.outputs:\n"
    "            raise RuntimeError('async vLLM returned no completion')\n"
    "        if hasattr(final_output, 'finished') and not final_output.finished:\n"
    "            raise RuntimeError('async vLLM stream ended before request finished')\n"
    "        if len(final_output.outputs) != 1:\n"
    "            raise RuntimeError(\n"
    "                f'expected one async completion, got {len(final_output.outputs)}'\n"
    "            )\n"
    "        sample = final_output.outputs[0]\n"
    "        response_ids = [int(token) for token in sample.token_ids]\n"
    "        rows = list(sample.logprobs or [])\n"
    "        if response_ids and not rows:\n"
    "            raise RuntimeError(\n"
    "                'async vLLM omitted selected-token logprobs for a nonempty response'\n"
    "            )\n"
    "        if len(rows) != len(response_ids):\n"
    "            raise RuntimeError(\n"
    "                f'async token/logprob mismatch: {len(response_ids)} vs {len(rows)}'\n"
    "            )\n"
    "        selected_logprobs = []\n"
    "        for index, token in enumerate(response_ids):\n"
    "            row = rows[index]\n"
    "            value = row.get(token) if hasattr(row, 'get') else None\n"
    "            if value is None:\n"
    "                raise RuntimeError(\n"
    "                    f'vLLM logprobs omitted selected token at position {index}'\n"
    "                )\n"
    "            selected_logprobs.append(float(value.logprob))\n"
    "        return {'token_ids': response_ids, 'logprobs': selected_logprobs}\n"
    "\n"
    "    async def wake_up(self):\n"
    "        await self.engine.wake_up()"
)
_apply(
    vllm_async_server_py,
    P8C_ENDPOINT_ANCHOR,
    P8C_ENDPOINT_NEW,
    sentinel="AppGen-bounded-raw-token-endpoint-v27",
    label="P8c add exact tokenized multimodal async endpoint",
)

P8D_DISPATCH_ANCHOR = (
    "        batch_size = len(gen_batch.batch)\n"
    "\n"
    "        # Initial observations from the environment"
)
P8D_DISPATCH_NEW = (
    "        # AppGen-bounded-async-dispatch-v27\n"
    "        _appgen_env_name = str(getattr(self.config.env, 'env_name', '')).lower()\n"
    "        if (hasattr(actor_rollout_wg, 'async_llm_servers') and\n"
    "                ('appgen' in _appgen_env_name or 'mobilegui' in _appgen_env_name)):\n"
    "            from verl_integration.mobilegui.async_rollout import (\n"
    "                run_bounded_async_vanilla_loop,\n"
    "            )\n"
    "            return run_bounded_async_vanilla_loop(\n"
    "                collector=self,\n"
    "                gen_batch=gen_batch,\n"
    "                async_manager=actor_rollout_wg,\n"
    "                envs=envs,\n"
    "                use_multiturn_transcript=_appgen_use_multiturn_transcript,\n"
    "                object_array=_appgen_obj_array,\n"
    "                previous_user_content=_appgen_prev_user_content,\n"
    "                truncate_action=_appgen_truncate_action,\n"
    "            )\n"
    "\n"
    "        batch_size = len(gen_batch.batch)\n"
    "\n"
    "        # Initial observations from the environment"
)
_apply(
    rollout_loop_py,
    P8D_DISPATCH_ANCHOR,
    P8D_DISPATCH_NEW,
    sentinel="AppGen-bounded-async-dispatch-v27",
    label="P8d dispatch AppGen async manager to bounded state machine",
)

P8D_METRICS_ANCHOR = (
    "        )\n"
    "        \n"
    "        return gen_batch_output"
)
P8D_METRICS_NEW = (
    "        )\n"
    "        # AppGen-bounded-async-metrics-v27\n"
    "        _appgen_async_metrics = getattr(\n"
    "            self, '_appgen_last_async_metrics', None\n"
    "        )\n"
    "        if isinstance(_appgen_async_metrics, dict):\n"
    "            gen_batch_output.meta_info['appgen_async_rollout_metrics'] = dict(\n"
    "                _appgen_async_metrics\n"
    "            )\n"
    "        \n"
    "        return gen_batch_output"
)
_apply(
    rollout_loop_py,
    P8D_METRICS_ANCHOR,
    P8D_METRICS_NEW,
    sentinel="AppGen-bounded-async-metrics-v27",
    label="P8d2 carry bounded async telemetry to the trainer",
)

P8E_TRAINER_METHOD_ANCHOR = "    def _validate(self):"
P8E_TRAINER_METHOD_NEW = (
    "    def _appgen_collect_multi_turn(self, gen_batch, envs, is_train):\n"
    "        \"\"\"AppGen-bounded-async-lifecycle-v27.\n"
    "\n"
    "        Wake all async replicas before collection and always sleep them\n"
    "        before actor/ref forward or update.  wake_up re-enters VERL's FSDP\n"
    "        sharding manager, so each PPO iteration observes the latest actor.\n"
    "        \"\"\"\n"
    "        _async = bool(getattr(self, 'async_rollout_mode', False))\n"
    "        _backend = (self.async_rollout_manager if _async\n"
    "                    else self.actor_rollout_wg)\n"
    "        if not _async:\n"
    "            return self.traj_collector.multi_turn_loop(\n"
    "                gen_batch=gen_batch, actor_rollout_wg=_backend,\n"
    "                envs=envs, is_train=is_train,\n"
    "            )\n"
    "        if self.config.actor_rollout_ref.rollout.mode != 'async':\n"
    "            raise RuntimeError('async rollout manager/config mode mismatch')\n"
    "        # AppGen-bounded-async-partial-wake-drain-v27: manager.wake_up()\n"
    "        # can succeed on only a subset of replicas before ray.get raises.\n"
    "        # Enclose the wake itself so every attempted wake is followed by\n"
    "        # a whole-manager sleep/reshard attempt.\n"
    "        _appgen_primary_error = None\n"
    "        try:\n"
    "            self.async_rollout_manager.wake_up()\n"
    "            return self.traj_collector.multi_turn_loop(\n"
    "                gen_batch=gen_batch,\n"
    "                actor_rollout_wg=_backend,\n"
    "                envs=envs,\n"
    "                is_train=is_train,\n"
    "            )\n"
    "        except BaseException as _appgen_exc:\n"
    "            _appgen_primary_error = _appgen_exc\n"
    "            raise\n"
    "        finally:\n"
    "            try:\n"
    "                self.async_rollout_manager.sleep()\n"
    "            except BaseException as _appgen_sleep_exc:\n"
    "                if _appgen_primary_error is None:\n"
    "                    raise\n"
    "                print(\n"
    "                    '[patch_verl_agent] secondary async sleep failure '\n"
    "                    f'after {_appgen_primary_error!r}: {_appgen_sleep_exc!r}'\n"
    "                )\n"
    "\n"
    "    def _validate(self):"
)
_apply(
    ray_trainer_py,
    P8E_TRAINER_METHOD_ANCHOR,
    P8E_TRAINER_METHOD_NEW,
    sentinel="AppGen-bounded-async-lifecycle-v27",
    label="P8e bracket async rollout with weight wake/sleep",
)

P8F_TRAIN_CALL_ANCHOR = (
    "                        gen_batch_output = self.traj_collector.multi_turn_loop(\n"
    "                                                                gen_batch=gen_batch,\n"
    "                                                                actor_rollout_wg=self.actor_rollout_wg,\n"
    "                                                                envs=self.envs,\n"
    "                                                                is_train=True,\n"
    "                                                                )"
)
P8F_TRAIN_CALL_NEW = (
    "                        gen_batch_output = self._appgen_collect_multi_turn(\n"
    "                            gen_batch=gen_batch, envs=self.envs, is_train=True,\n"
    "                        )\n"
    "                        _appgen_async_metrics = gen_batch_output.meta_info.pop(\n"
    "                            'appgen_async_rollout_metrics', None\n"
    "                        )\n"
    "                        if isinstance(_appgen_async_metrics, dict):\n"
    "                            metrics.update(_appgen_async_metrics)"
)
_apply(
    ray_trainer_py,
    P8F_TRAIN_CALL_ANCHOR,
    P8F_TRAIN_CALL_NEW,
    sentinel="gen_batch_output = self._appgen_collect_multi_turn(",
    label="P8f route training collection through async lifecycle",
)

P8G_VAL_CALL_ANCHOR = (
    "            test_output_gen_batch = self.traj_collector.multi_turn_loop(\n"
    "                                                    gen_batch=test_gen_batch,\n"
    "                                                    actor_rollout_wg=self.actor_rollout_wg,\n"
    "                                                    envs=self.val_envs,\n"
    "                                                    is_train=False,\n"
    "                                                    )"
)
P8G_VAL_CALL_NEW = (
    "            test_output_gen_batch = self._appgen_collect_multi_turn(\n"
    "                gen_batch=test_gen_batch, envs=self.val_envs, is_train=False,\n"
    "            )"
)
_apply(
    ray_trainer_py,
    P8G_VAL_CALL_ANCHOR,
    P8G_VAL_CALL_NEW,
    sentinel="test_output_gen_batch = self._appgen_collect_multi_turn(",
    label="P8g route held-out collection through async lifecycle",
)

# AsyncLLMServerManager constructs every vLLM engine in the awake state during
# init_workers(), while fit() restores the resumed FSDP actor only afterwards.
# Put the engines to sleep immediately so the first collection's wake_up()
# must re-enter VERL's sharding manager and load the restored checkpoint
# weights.  Without this transition, the first v27 rollout can silently use
# the base model that existed before _load_checkpoint().
P8H_INITIAL_SLEEP_ANCHOR = (
    "            self.async_rollout_manager = AsyncLLMServerManager(\n"
    "                config=self.config.actor_rollout_ref,\n"
    "                worker_group=self.actor_rollout_wg,\n"
    "            )"
)
P8H_INITIAL_SLEEP_NEW = (
    P8H_INITIAL_SLEEP_ANCHOR
    + "\n"
    "            # AppGen-bounded-async-initial-sleep-v27\n"
    "            # fit() restores the resume checkpoint after init_workers();\n"
    "            # force the first async wake to load resumed actor weights.\n"
    "            self.async_rollout_manager.sleep()\n"
    "            print('[patch_verl_agent] async rollout initialized asleep; first wake syncs resumed actor')"
)
_apply(
    ray_trainer_py,
    P8H_INITIAL_SLEEP_ANCHOR,
    P8H_INITIAL_SLEEP_NEW,
    sentinel="AppGen-bounded-async-initial-sleep-v27",
    label="P8h force first async wake to load resumed actor weights",
)

_p8_required = {
    vllm_async_server_py: (
        "AppGen-vllm-v1-non-block-signature-v28",
        "AppGen-bounded-async-engine-cap-v27",
        "AppGen-async-vllm-zero-swap-v1",
        "AppGen-vllm-disable-cascade-attn-v1",
        "AppGen-raw-token-sampling-contract-v27",
        "AppGen-vllm-hopper-fa2-stability-v1",
        "AppGen-bounded-raw-token-endpoint-v27",
    ),
    rollout_loop_py: (
        "AppGen-bounded-async-dispatch-v27",
        "AppGen-bounded-async-metrics-v27",
    ),
    ray_trainer_py: (
        "AppGen-bounded-async-lifecycle-v27",
        "AppGen-bounded-async-partial-wake-drain-v27",
        "AppGen-bounded-async-initial-sleep-v27",
        "gen_batch_output = self._appgen_collect_multi_turn(",
        "test_output_gen_batch = self._appgen_collect_multi_turn(",
    ),
}
for _p8_path, _p8_sentinels in _p8_required.items():
    _p8_source = _p8_path.read_text()
    _p8_missing = [value for value in _p8_sentinels if value not in _p8_source]
    if _p8_missing:
        print(
            f"[patch_verl_agent] FATAL: incomplete P8 async rollout patch "
            f"for {_p8_path}: {_p8_missing}"
        )
        raise SystemExit(1)


# ── Patch 9: store Qwen3-VL pixels in their consumed BF16 precision ──────
# Qwen's image processor emits float32 pixel_values on CPU. A normal AppGen
# screen is about 63 MB at that dtype, so a multi-turn rollout can put roughly
# 145 GB of unnecessary float32 vision payload in Ray. Qwen3VL casts those
# pixels to model.visual.dtype (BF16 for the pinned SFT) before its first visual
# operation. Cast only the floating pixel payload at creation; keep grid/shape
# tensors exact and multi_modal_data's PIL image untouched for vLLM inference.
P9_MM_STORAGE_ANCHOR = (
    "            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')\n"
    "            image_grid_thw = image_inputs['image_grid_thw']\n"
    "            row_dict['multi_modal_inputs'] = {key: val for key, val in image_inputs.items()}"
)
P9_MM_STORAGE_NEW = (
    "            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')\n"
    "            image_grid_thw = image_inputs['image_grid_thw']\n"
    "            # AppGen-Qwen3VL-BF16-vision-storage-v1\n"
    "            # The visual tower consumes BF16 and casts to its dtype before\n"
    "            # its first operation. Packing here halves Ray memory pressure.\n"
    "            _appgen_pixel_keys = {'pixel_values', 'pixel_values_videos'}\n"
    "            row_dict['multi_modal_inputs'] = {\n"
    "                key: (val.to(dtype=torch.bfloat16)\n"
    "                      if key in _appgen_pixel_keys and\n"
    "                      isinstance(val, torch.Tensor) and\n"
    "                      val.is_floating_point() else val)\n"
    "                for key, val in image_inputs.items()\n"
    "            }\n"
    "            for _appgen_key in _appgen_pixel_keys:\n"
    "                _appgen_value = row_dict['multi_modal_inputs'].get(_appgen_key)\n"
    "                if (_appgen_value is not None and\n"
    "                        isinstance(_appgen_value, torch.Tensor) and\n"
    "                        _appgen_value.is_floating_point() and\n"
    "                        _appgen_value.dtype != torch.bfloat16):\n"
    "                    raise RuntimeError(\n"
    "                        f'AppGen BF16 vision packing failed for {_appgen_key}: '\n"
    "                        f'{_appgen_value.dtype}'\n"
    "                    )"
)
_apply(
    rollout_loop_py,
    P9_MM_STORAGE_ANCHOR,
    P9_MM_STORAGE_NEW,
    sentinel="AppGen-Qwen3VL-BF16-vision-storage-v1",
    label="P9 pack Qwen3-VL vision payload as BF16",
)

if "AppGen-Qwen3VL-BF16-vision-storage-v1" not in rollout_loop_py.read_text():
    print("[patch_verl_agent] FATAL: incomplete P9 BF16 vision-storage patch")
    raise SystemExit(1)


print("[patch_verl_agent] done.")
