# AED: Adaptive Environment Design

This is the repository for **Adaptive Environment Design for Generalizable Mobile GUI Agents** (AAAI 2027). AED trains a vision-language agent to operate mobile apps from screenshots. AppGen creates interactive apps with navigation graphs and tasks whose success the simulator can verify. AED uses those outcomes to choose which apps the agent practices next.

## How the pieces fit together

1. **Generate or load apps.** AppGen plans screens and transitions from an app category, renders the screens with Chromium, and verifies the resulting environment. The published pools let researchers start with existing graphs, screenshots, and tasks. [Environment and data guide](docs/data.md)
2. **Teach the action format.** Supervised fine-tuning (SFT) starts from Qwen3-VL-8B-Instruct. The published navigation, grounding, and completion examples pair a screenshot and instruction with a target `mobile_use` action. [SFT recipe](docs/training.md#supervised-fine-tuning)
3. **Train with an adaptive curriculum.** The agent tries each task several times. The simulator checks completion, and the curriculum uses the mix of successes and failures to prioritize apps for replay. First visits score new environments. Replayed tasks supply policy updates through group relative policy optimization (GRPO). The training guide also covers reward and replay ablations, resuming a run, and exporting its checkpoint. [Adaptive training recipe](docs/training.md#adaptive-ued-grpo)
4. **Measure generalization.** Researchers can evaluate a local export on 107 tasks across 30 held-out AppGen apps. The separate Docker benchmark workflow evaluates the released checkpoint on seven static GUI suites, 116 AndroidWorld tasks, and 50 tasks across ten unseen Android apps. [AppGen evaluation](docs/training.md#evaluate) · [Released checkpoint evaluation](repro/README.md)

**Release results.** All nine benchmark suites have three valid runs. AndroidWorld scores **49.71 ± 0.90%** and unseen-app generalization scores **48.67 ± 4.16%** (mean ± sample standard deviation). The bundled records support offline verification. [Full benchmark results](repro/results/2026-12-10/summary.csv)

**Training status.** The reconstructed recipe includes pinned inputs and a validated generation image. Full SFT and GRPO image validation, distributed training smoke tests, and confirmation of the released checkpoint’s exact training lineage remain open. [Validation status](docs/release_status.md) · [Provenance](docs/reproducibility.md)

## Repository map

| Area | What lives here |
| --- | --- |
| Environment generation and interaction | [main.py](main.py) runs the generator with the [catalog and configuration](config/) and [prompts](prompts/). The [simulator source](src/) implements rendering, state transitions, action parsing, and task verification. |
| Data and training | [training/](training/) contains input locks, download and validation commands, and the SFT and GRPO entry points. The [verl integration](verl_integration/) connects the curriculum teacher to distributed rollouts and policy updates. |
| Export and evaluation | The [checkpoint exporter](scripts/export_verl_fsdp_to_hf.py) merges actor shards and validates the model, tokenizer, processor, and prompt. [eval/](eval/) contains synthetic held-out and static benchmark evaluators. |
| Android benchmarks and results | [benchmark/](benchmark/) and [data/](data/) supply Android tasks and app metadata. [repro/](repro/) contains the Docker launchers, frozen evaluator, and verification tools. [repro/results/](repro/results/) stores run records and summaries. |

## Models and training data

These links point to the immutable revisions used by the release. They were
checked as publicly accessible without authentication on December 11, 2026.
The download commands verify the corresponding file locks.

| Artifact | Pinned download | Purpose |
| --- | --- | --- |
| Released AED checkpoint | [AppGen Qwen3 AED, v32r12 step 100](https://huggingface.co/luca0621/appgen-qwen3-uedgrpo-ngc-amex-pbrs-v32r12-step100/tree/58be2eec39b1f31291347b9153e55d7ccec91b5d) | Model used for the completed benchmark runs |
| Base model | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) | Starting weights for reconstructed SFT |
| SFT initializer | [AppGen Qwen3 NGC, arm E](https://huggingface.co/namhokaist/appgen-qwen3-vl-8b-sft-ngc-amex-avariant-E-ngc-lr2p5e7-1ep/tree/6cdf0aa413850771f9a6f4c4da38f53d9d060f1c) | Initializer for the reconstructed GRPO recipe; its exact binding to v32r12 remains unverified |
| SFT dataset | [AppGen NGC v1](https://huggingface.co/datasets/luca0621/appgen-sft-ngc-v1/tree/769ea99dbc4ff190048ae0db37eb6310dba595e0) | Qwen3 normalized split: 3,588 training exposures and 1,912 unique images |
| Environment datasets | [AppGen training data](https://huggingface.co/datasets/luca0621/appgen-training-data/tree/fed731b4dfa58118cb3014cf2656a42b6ae92f0d) | Locked train inventory: 381 environment graphs; separate held-out split: 30 environments / 107 tasks |

The checkpoint's [exact system prompt](https://huggingface.co/luca0621/appgen-qwen3-uedgrpo-ngc-amex-pbrs-v32r12-step100/blob/58be2eec39b1f31291347b9153e55d7ccec91b5d/appgen_system_prompt.txt)
is verified by [repro/release.json](repro/release.json). Training input identities
and file checksums are in [training/locks](training/locks).
[Data acquisition](docs/data.md) gives the fetch, verification, and materialization
commands. Weights, datasets, and runtime caches are downloaded separately.

## Evaluate the released checkpoint

Use Linux x86_64 with Docker, NVIDIA Container Toolkit, a compatible NVIDIA
driver, tmux, Python 3.11+, and `flock`. Android benchmarks also require KVM at
`/dev/kvm`. Model inference and the Android device run in separate Docker images.

```bash
bash repro/run.sh build
# Wait for the printed tmux build session to finish successfully.
export APPGEN_GPU=2  # This server uses GPU 2; choose an assigned GPU on another host.
bash repro/run.sh static --suite vwb_ag --limit 3
bash repro/run.sh android-world --tasks ContactsAddContact
bash repro/run.sh category --tasks ShoppingShoptCreateListTask
```

Follow the [environment audits and full campaign instructions](repro/README.md)
before running three repetitions of every benchmark. The launcher keeps long
jobs under tmux. To verify the bundled results without a GPU or network access:

```bash
python -m repro.verify_results repro/results/2026-12-10/receipts/manifest.json --require-complete
```

## Generate environments and train

Start with [training](docs/training.md) and [data acquisition](docs/data.md).
[Dockerfile.training](Dockerfile.training) provides separate `generation`, `sft`,
and `grpo` targets. Their dependency locks are independent of evaluation.

The public training commands run as Python modules. Use `training.inputs` for models and SFT data, `training.pools` for environment pools, and `training.prepare_sft` to materialize the supervised split. Launch training with `python -m training.sft` or `python -m training.grpo`. The training guide gives the container mounts and full commands for each stage.

The reconstructed SFT and GRPO recipes require two and eight assigned GPUs,
respectively. Use CPU-only `--plan` commands before allocating training hardware.
The current server only authorizes GPU 2, so it cannot run those full recipes
unchanged. Live environment generation requires an explicitly supplied provider
credential; the published input-download and checkpoint-evaluation paths do not.

## Source layout and release archive

Read the [code map](docs/code_map.md) for component roles and dependencies.
The [provenance guide](docs/reproducibility.md) documents training assumptions,
dependency versions, and known differences from the paper.

Create the complete training-and-evaluation source archive with:

```bash
python -m training.release_export .repro/releases/aed-source.tar.gz
python -m training.release_export --verify .repro/releases/aed-source.tar.gz
```

`SOURCE_MANIFEST.json` describes the combined source snapshot.
`repro/evaluation_source_manifest.json` retains the original verified evaluation
snapshot. Export permits documentation updates while checking the evaluated
runtime and result bytes against that original snapshot. The evaluation-only
`repro.export` command does not include training; use the command above for the
complete release. Third-party AndroidWorld notices remain in `benchmark/` and
`repro/paper_runtime/`.
