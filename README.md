# AED: Adaptive Environment Design

Camera-ready checkpoint evaluation for AAAI 2027.

**Release preparation in progress:** the Dockerized evaluation code is ready for review. Three corrected AndroidWorld runs are underway. Final results will be added after all runs pass verification. The seven static benchmarks and app-generalization benchmark already have three valid runs each.

This standalone source package runs the released checkpoint on seven static
benchmarks, AndroidWorld, and the 50-task app-generalization suite.

Read [the evaluation instructions](repro/README.md) for host requirements,
the pinned evaluation protocol, current validation results, and known limits.

```bash
bash repro/run.sh build
# Wait for the printed tmux build session to finish successfully.
export APPGEN_GPU=0  # Choose your physical GPU; the development server uses 2.
bash repro/run.sh static --suite vwb_ag --limit 3
bash repro/run.sh android-world --tasks ContactsAddContact
bash repro/run.sh category --tasks ShoppingShoptCreateListTask
# Audit each task's environment twice without running the model:
bash repro/run.sh android-world --audit_only
bash repro/run.sh category --audit_only
# Wait for both audit.json reports to pass, then run three full repetitions:
bash repro/run.sh campaign
```

The build downloads and verifies the locked SDK and application artifacts.
The public checkpoint and benchmark data are downloaded into `.repro/` when
needed. No API token is required. Host Docker, NVIDIA drivers, tmux, and KVM
are required; model inference and Android run inside Docker.

`SOURCE_MANIFEST.json` records every packaged file's SHA-256 checksum.
Third-party AndroidWorld notices are retained in `benchmark/` and
`repro/paper_runtime/`. Historical receipts and new smoke checks are labeled
separately from completed full benchmark runs.
