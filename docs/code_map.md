# Code map

| Classification | Paths | Entry points and evidence |
| --- | --- | --- |
| Canonical evaluation release | repro/run.sh, repro/release.json, repro/paper_runtime/, eval/eval_*_aw.py | Pinned checkpoint, frozen tasks, corrected Android infrastructure, native scoring and portable receipts |
| Canonical generation implementation | main.py, config/, src/catalog.py, planner.py, skeleton.py, pipeline.py, renderer.py, verifier.py, simulator_audit.py | Catalog and task constraints become executable graphs and Chromium screenshots |
| Shared dependencies | src/environment.py, launcher.py, topology.py, history_format.py, mobile_transcript.py | Shared state transitions, actions, navigation, and history contracts |
| Shared dependencies | train_swift.py, src/swift_dataset*.py, src/swift_plugin*.py, src/mutations.py | The verl bridge imports the Swift parser, pool and materialization helpers, and mobile reward scorer. Legacy computer_use paths are shared code. The v32 configuration disables mutations. |
| Canonical SFT data evidence | scripts/build_sft_nav_ground_completion_frozen_v1.py, training/prepare_sft.py, training/sft.py | The archived builder requires sealed v2r7 inputs. The public materializer uses the separately serialized Hub NGC split. The arm E sidecars establish exposure counts and training geometry. |
| Canonical GRPO implementation | src/ued_teacher.py, verl_integration/ued_bridge.py, mobilegui/, patch_verl_agent.py, score_only_mask.py | Supplies task rows, scores completed rollouts, masks first visits and padding, and saves curriculum state. The shared launcher receives the reconstructed v32 settings. |
| Shared dependencies | verl_integration/group_gated_credit.py and observability modules | The patched trainer imports these modules. The recipe disables group-gated credit. |
| Required ablation | training/grpo.py, src/ued_teacher.py | Sparse reward and matched replay selectors reconstruct camera-ready Tables 10 and 11. |
| Historical control | scripts/run_q3_simple_path_grpo.sh, verl_integration/SIMPLE_PATH_CURRICULUM.md | Fixed path stages documented in origin/grpo_ued_train at 750fce4 |
| Canonical export and synthetic evaluation | scripts/export_verl_fsdp_to_hf.py, eval/eval_appgen.py | Merges actor shards, validates model assets and evaluates with the exported prompt |
| Historical | train.py, src/grpo_trainer.py, generic SFT scripts, B200 launchers, old downloader and private-image overlays | Research source remains available in the original repository. The observed v32 route uses verl and Swift SFT. |
| Required for external baseline-score replication | Code2World, MobileRL and other named baseline adapters | Their own weights and adapters are independent of AED. Baseline environments and reproducibility are outside this checkpoint release. |
| Unresolved | Resolved v32r12 launch, exact consumed-pool manifest, original AndroidWorld receipt | The export records the step-100 actor source and prompt but leaves the training contract empty. |

The import ledger records original bytes and source revision. The lineage review used origin/grpo_ued_train at 750fce45b6dfb8550c352be950582a1bbccd654d, including 59b418a and 661c330. The benchmark work appears on origin/ttran_dev at dfc283f01df4c3beb2c3f1a9498002337e3b79cd. [Import ledger](../training/imports.json)
