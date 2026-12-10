# AED: Adaptive Environment Design

Training and evaluation code for **Adaptive Environment Design for Generalizable
Mobile GUI Agents**, AAAI 2027. This repository includes AppGen environment
generation, SFT data preparation and training, adaptive UED-GRPO, checkpoint
export, and Dockerized benchmark evaluation.

**Evaluation is complete:** all nine benchmark suites have three valid runs.
AndroidWorld scores **49.71 ± 0.90%** and app generalization scores
**48.67 ± 4.16%** (mean ± sample standard deviation). See the
[full results](repro/results/2026-12-10/summary.csv) and
[evaluation instructions](repro/README.md).

**Training is a reconstructed recipe.** Its code, pinned inputs, and generation
image are available. Full SFT/GRPO image validation and distributed training
smokes remain pending; the exact training lineage of the released checkpoint
is not fully established. See [validation status](docs/release_status.md) and
[provenance](docs/reproducibility.md) for the evidence and remaining gaps.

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

| Stage | Entry point |
| --- | --- |
| Generate AppGen environments | `main.py`, `src/`, `config/`, `prompts/` |
| Fetch and verify models / SFT data | `python -m training.inputs` |
| Fetch and audit environment pools | `python -m training.pools` |
| Materialize the NGC SFT split | `python -m training.prepare_sft` |
| SFT, including resume | `python -m training.sft` |
| Adaptive UED-GRPO and documented controls | `python -m training.grpo`, `verl_integration/` |
| Export a training checkpoint | `scripts/export_verl_fsdp_to_hf.py` |
| Evaluate a local export on synthetic held-out tasks | `eval/eval_appgen.py` |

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
