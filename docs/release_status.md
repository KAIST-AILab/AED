# Release status

This snapshot provides the checkpoint evaluation package and reconstructed training entry points. Exact end-to-end training reproduction remains unverified.

- The portable verifier recomputes 24 valid run receipts across the seven static suites and app generalization. Corrected AndroidWorld evaluation was in progress. The earlier 35.63% aggregate remains invalidated, and the 47.99% counterfactual is diagnostic. The original 48.71% paper receipt remains unavailable.
- Public metadata verifies the pinned base and arm E revisions, published NGC bundle, all 12 seed paths and the environment inventory. The NGC JSONL passed schema and exposure checks across all 3,588 rows. Full image and weight acquisition and overlap validation remain pending.
- The generation image built successfully. A focused CPU run passed 258 tests, with 15 skipped and four deselected cases involving optional or full runtime components. The strict PLR-perp, coordinate, and resume contracts passed. The combined source archive verified all 720 listed source files.
- Distributed optimizer update, save/resume, export and inference smoke require assigned hardware. The development host has one authorized GPU, occupied by evaluation. Full SFT and GRPO image and training checks remain pending.
- The nine-suite Docker launcher targets the released checkpoint. Support for arbitrary exports in those Docker suites is deferred until the handoff completes. The synthetic held-out evaluator accepts exported checkpoints.
- Third-party notices remain with AndroidWorld and the upstream verl-agent files. The owner should confirm the first-party release license and redistribution terms for external generation assets and baselines before official publication.

## Review sequence

1. Preserve the evaluation handoff and frozen task bytes.
2. Review the provenance-preserving AppGen and verl imports.
3. Review the portability changes, input locks and replay controls.
4. Validate image targets, distributed smoke and source archive.
5. Incorporate the corrected AndroidWorld receipts before tagging the release.
