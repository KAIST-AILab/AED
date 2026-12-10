# Release status

Updated December 11, 2026. The repository contains the completed checkpoint
evaluation release and reconstructed generation, SFT, UED-GRPO, checkpoint-export,
and synthetic held-out evaluation workflows.

## Completed evaluation

All nine benchmark suites have three valid complete runs: **27 runs total**.
The portable verifier recomputes their metrics from the included records.
Corrected AndroidWorld runs scored 50.43%, 50.00%, and 48.71%, giving
**49.71 ± 0.90%**. All three completed 116 tasks without recorded infrastructure
failures. App generalization scored **48.67 ± 4.16%** across three 50-task runs.
See the [complete results](../repro/results/2026-12-10/summary.csv) and
[evaluation guide](../repro/README.md).

The earlier AndroidWorld 35.63% aggregate remains invalidated, and the 47.99%
counterfactual remains diagnostic. The original paper receipt reporting 48.71%
has not been recovered; the new runs have their own documented configuration.

## Available training code and inputs

- Generation, NGC data preparation, SFT, adaptive UED-GRPO and documented controls,
  resume handling, checkpoint export, and AppGen held-out evaluation are included.
- [Public model and dataset links](data.md) specify pinned revisions. The released
  checkpoint, Qwen base, candidate SFT initializer, NGC bundle, and environment
  repository were verified public and ungated on December 11, 2026. The released
  prompt matches its locked SHA-256.
- Initial engineering validation recorded a successful generation-image build,
  258 passing CPU tests, 15 skipped tests, and four deselected cases requiring
  optional/full runtime components. Strict PLR-perp, coordinate, and resume
  contract checks passed. The NGC JSONL passed schema/exposure checks for all
  3,588 rows. These are prior validation records, not full training runs.
- The complete source exporter includes training and evaluation and preserves
  the original evaluation manifest separately. The root README and documentation
  now describe both workflows and the completed evaluation results.

## Still unverified

- Full SFT/GRPO image builds and runtime validation remain pending. A distributed
  optimizer-update, save/resume, export, and inference smoke needs assigned hardware. The
  development server authorizes only GPU 2; the reconstructed recipes require
  two and eight assigned GPUs. The resident evaluation model remains loaded.
- Exact v32r12 initialization, resolved launch configuration, historical optimizer
  plugin, and consumed environment order remain incompletely recovered. The
  published initializer is a candidate supported by sidecars; do not describe
  the reconstructed recipe as a proven exact retraining of the released model.
- Full image/weight acquisition and complete decoded-image/semantic overlap
  audits remain pending. Metadata accessibility and locked inventories do not
  imply these large payloads have been downloaded and audited here.
- The nine-suite Docker workflow verifies the released checkpoint identity.
  Arbitrary exported models are supported by synthetic held-out evaluation;
  support in the nine-suite release workflow remains separate work.
- Confirm first-party licensing and external asset/baseline redistribution terms
  before official publication. Third-party notices remain with their sources.

Use [training instructions](training.md), [the code map](code_map.md), and
[provenance](reproducibility.md) to review the remaining work. No full training
reproduction is claimed from source imports, unit checks, or an image build.
