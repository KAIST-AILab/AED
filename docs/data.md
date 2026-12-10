# Acquire and verify training data

Run large downloads under tmux. Use the generation image for model, NGC and environment acquisition. It needs network access and writes only to the explicitly mounted input and cache directories.

From the repository root, start a tmux session if you are not already in one:

```bash
tmux new-session -s aed-data
```

Then build the generation image and define absolute directories:

```bash
docker build --platform linux/amd64 -f Dockerfile.training --target generation -t aed-generation:local .
export DATA_DIR="$PWD/.repro/training-inputs"
export RUN_DIR="$PWD/.repro/training-runs"
export CACHE_DIR="$PWD/.repro/training-cache"
mkdir -p "$DATA_DIR" "$RUN_DIR" "$CACHE_DIR"
```

```bash
for asset in base sft ngc; do
  docker run --rm -v "$DATA_DIR:/inputs" -v "$CACHE_DIR:/cache" aed-generation:local \
    python -m training.inputs fetch "$asset" "/inputs/$asset"
done
docker run --rm -v "$DATA_DIR:/inputs" -v "$CACHE_DIR:/cache" aed-generation:local \
  python -m training.pools fetch /inputs/envs
docker run --rm -v "$DATA_DIR:/inputs:ro" aed-generation:local \
  python -m training.pools audit /inputs/envs
```

Use `verify` in place of `fetch` for locally copied input trees. Model and NGC locks verify file sizes and SHA-256 or commit-bound Git blob IDs. The public pool lock covers graphs, PNG observations, and the launcher registry, totaling about 8.2 GB. `--split heldout` selects only the 30 held-out applications. The environment audit checks all graph image references, rejects exact shared train/held-out graphs, and checks the 30 environments and 107 task rows. Environments can share generic launcher visuals and app categories. Full decoded image and semantic task audits remain pending.

| Artifact | Source and membership |
| --- | --- |
| Qwen base | [Qwen/Qwen3-VL-8B-Instruct, pinned revision](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) |
| SFT initializer candidate | [Published AppGen arm E, step 113](https://huggingface.co/namhokaist/appgen-qwen3-vl-8b-sft-ngc-amex-avariant-E-ngc-lr2p5e7-1ep/tree/6cdf0aa413850771f9a6f4c4da38f53d9d060f1c); historical binding to the released GRPO run is unverified |
| NGC | [AppGen SFT NGC v1, pinned revision](https://huggingface.co/datasets/luca0621/appgen-sft-ngc-v1/tree/769ea99dbc4ff190048ae0db37eb6310dba595e0), Qwen3 normalized training split |
| Environment data | [AppGen training data, pinned revision](https://huggingface.co/datasets/luca0621/appgen-training-data/tree/fed731b4dfa58118cb3014cf2656a42b6ae92f0d), train inventory of 150 preload and 231 generated graphs, plus separate `eval_v1_30` |
| Seed curriculum | Ten source paths plus the two v32 additions, totaling 12 seed environments and 44 task rows. The runner resolves the paths against the mounted data root. |
| Generation assets | Repository category catalog, constraints and prompts, Chromium revision locked by Playwright, and optional provider-dependent online outputs |

The [released AED checkpoint](https://huggingface.co/luca0621/appgen-qwen3-uedgrpo-ngc-amex-pbrs-v32r12-step100/tree/58be2eec39b1f31291347b9153e55d7ccec91b5d)
is downloaded by the [evaluation workflow](../repro/README.md). It is separate
from the reconstructed training initializer above. All five pinned model/data
revisions were checked as public and ungated on December 11, 2026. The downloader
locks contain their full revisions and selected-file digests.

Materialize the training split without starting training. Paths in the JSONL refer to the mounted asset tree and must remain accessible in Swift.

```bash
docker run --rm -v "$DATA_DIR:/inputs:ro" -v "$RUN_DIR:/runs" aed-generation:local \
  python -m training.prepare_sft /inputs/ngc /runs/ngc-train.jsonl
```

The historical frozen builder consumes a sealed v2r7 source manifest and paired canonical navigation and G400 JSON. The Hub bundle packages a portable JSONL with content-addressed images. The two known serialized hashes differ. The builder and materializer verify their respective inputs.

Gemini, OpenAI, and Anthropic generation clients read `GOOGLE_API_KEY` or `GEMINI_API_KEY`, `OPENAI_API_KEY`, and `ANTHROPIC_API_KEY` respectively. Calls are billable and generation can issue several requests per environment. Specify a small scope, review provider pricing before running, and record model IDs, prompts, and generated artifacts. Provider model aliases and responses can change. Asset-bank helpers can use external images when configured. Review their licenses before redistributing an output pool.
