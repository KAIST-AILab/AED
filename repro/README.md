# AAAI 2027 checkpoint reproduction

This workflow packages checkpoint evaluation on the seven static suites,
AndroidWorld, and the 50-task unseen-app suite. The repository also includes
[generation and training](../docs/training.md), with
[pinned model and dataset downloads](../docs/data.md). The model and data are
public; inference needs no API key.

<!-- RESULT_STATUS_START -->
**Evaluation status: all nine benchmarks have three valid complete runs (27 runs).**
AndroidWorld was rerun from fresh devices after correcting answer forwarding and
moving app baselines outside Android package-data cleanup. Missing baselines
or infrastructure failures stop evaluation.

| Benchmark | Three-run mean (%) | Sample SD |
| --- | ---: | ---: |
| ScreenSpot | 85.69 | 0.00 |
| ScreenSpot-v2 | 89.54 | 0.00 |
| FuncPred | 59.85 | 0.00 |
| RefExp | 85.66 | 0.00 |
| VWB-AG | 82.52 | 0.00 |
| VWB-EG | 81.60 | 0.00 |
| MoTIF | 67.78 | 0.00 |
| AndroidWorld | 49.71 | 0.90 |
| App generalization | 48.67 | 4.16 |

The current result bundle is `results/2026-12-10/`. The earlier AndroidWorld
35.63 ± 2.21% aggregate is invalidated and retained under `results/2026-12-09/`
for diagnosis. Its answers were hidden from native validators by a wrapper
state bug. The 47.99% retrospective diagnostic was never used as a benchmark score.
Static and app-generalization runs were unaffected and are retained unchanged.
<!-- RESULT_STATUS_END -->

Current three-run result records are in `results/2026-12-10/`. These are container rerun
scores; they differ from the paper references. The first full
AndroidWorld attempt is invalid because 16 tasks encountered infrastructure
errors (two text-encoding errors, one disconnected-modem SMS setup error, and
13 accessibility errors following a reconnect). It is excluded from aggregate
scoring. The release fixes UTF-8 text I/O, retains the selected accessibility
method across reconnections, and supplies an IPv6-capable private network for
the emulator modem. The evaluation container also receives its paired device's
temporary console token, and console rejections are treated as transport errors
even when ADB exits successfully. Standard Android preflight checks incoming SMS delivery.
The earlier AndroidWorld runs used these transport corrections, but the later
answer-cache finding invalidates their aggregate, as described above.
The third category run reached all 50 tasks, but the original completion gate
classified every exception as infrastructure failure. One exception was the
model's `open_app("Browser")`: the archived launcher recognizes the lowercase
special alias `browser`, whereas `Browser` falls through to an unknown package
and Android rejects it. The native harness already assigned this episode zero.
The release now distinguishes this narrowly evidenced action error from device,
setup, and evaluator failures. It preserves the original traceback and score;
no task is rerun, removed, or replaced. The original `incomplete.json` remains
in the receipt bundle with a checksum-bound `completion-review.json`.
The classification and model-action evidence are in
`results/2026-12-09/action-error-review/`. Known-app launch failures and transport
errors still block aggregation. The archived alias mapping is unchanged.
The pinned Transformers version emits a Mistral-tokenizer warning for this
Qwen checkpoint. The serialized tokenizer and loaded tokenizer were compared
on the exact system prompt, multilingual text, and tool calls; token IDs and
the pre-tokenizer match. No tokenizer patch is applied. The verification
receipt is `results/2026-12-09/android-infrastructure-smoke/tokenizer-check.json`.
The checkpoint also passed all four targeted infrastructure smoke tasks: SMS
reply, SMS send, Wi-Fi off, and Wi-Fi-off verification. Native validators confirm
all four outcomes; receipts are in `results/2026-12-09/android-infrastructure-smoke/`.
Two-pass audits passed for all 116 AndroidWorld and 50 app-generalization task
environments: 332 task checks, zero errors. Release validation passed
58 regression checks and three consecutive fresh-device readiness checks
(80, 110, and 89 seconds). Records are in `results/2026-12-09/environment-validation/`.
Those earlier checks exercised setup and transport, but missed answer delivery
to the native information-retrieval validators. The correction adds positive,
negative, and cross-task answer-state tests. All 67 updated regression checks
passed, and the checkpoint passed `NotesIsTodo`, `NotesMeetingAttendeeCount`, and
`TasksHighPriorityTasks` with their native validators on the final corrected image.
A controlled Android framework restart reproduced deletion of the old snapshot
root because Android treated `/data/data/android_world` as an unknown package.
The release stores native snapshots under `/data/local/tmp/android_world/snapshots`.
On the corrected image, all 24 baseline directories and a test marker survived
the same restart. Reconnection retained root and the accessibility method;
deliberately removing a test baseline made the integrity check fail as required.
Failed restores and failed post-episode integrity checks stop evaluation without
regenerating fixtures. The frozen task definitions and native validators are unchanged.
The final evidence is `results/2026-12-10/aw-investigation/final-fix-validation.json`
and its adjacent smoke and framework-probe records. These targeted checks do
not substitute for the three fresh full AndroidWorld runs.

The checkpoint was validated inside Docker on GPU 2 under tmux. Live smoke
receipts are in `results/2026-12-07/`: AndroidWorld ContactsAddContact passed in
10 steps; category ShoppingShoptCreateListTask passed in nine steps, confirmed
by its database validator. All ten category apps, six databases, and ten
baselines passed preflight. Smoke results are separate from full benchmark scores.

The original category-run records were recovered from the project's archived
July 28 evaluation bundle. Its 29/50, 26/50, and 25/50 successes yield the paper's
53.3 ± 4.2%. `historical_category.json` identifies those historical results;
new container results are stored separately under `.repro/jobs/`.

## Host requirements

Use Linux x86_64 with Docker, NVIDIA Container Toolkit, a compatible NVIDIA
driver, and `/dev/kvm` for Android evaluations. Android uses a private 8 GiB
tmpfs disk and preloads its read-only system images to avoid shared-disk boot
stalls; allow this memory in addition to the model and Python runtime.
The bootstrap downloader uses
Python 3.11+ and the launcher uses tmux and `flock` (util-linux). Python packages, Android SDK, emulator,
apps, and benchmark harness execute inside the image; no host Conda environment
or SDK is mounted. Allow disk space for model weights, datasets, image layers,
and emulator data. The development host has an A100 80 GB; a minimum GPU-memory
requirement has not yet been measured.

## Build and run

From the repository root:

```bash
bash repro/run.sh build
tmux ls
# Attach to the session printed by the launcher to follow the build.

export APPGEN_GPU=2  # Select one physical GPU; this server uses GPU 2 only.
bash repro/run.sh static --suite vwb_ag --limit 3
bash repro/run.sh android-world --tasks ContactsAddContact
bash repro/run.sh category --tasks ShoppingShoptCreateListTask
```

After the smoke tests pass:

```bash
# Audit fixtures, observations, native validators, and cleanup twice per task.
# These diagnostics do not run the model or produce benchmark scores.
bash repro/run.sh android-world --audit_only
bash repro/run.sh category --audit_only
# Wait for both audit.json reports to say "passed" before the full campaign.
bash repro/run.sh campaign
# Or queue a subset, still with three full runs per benchmark:
bash repro/run.sh campaign --benchmarks static
bash repro/run.sh campaign --benchmarks android-world category
```

The campaign queues GPU evaluations sequentially and reports the mean and sample
standard deviation (ddof=1) of three complete runs per benchmark. Static repeats
retain their pinned inputs and decoding settings. Standard AndroidWorld repeats
use task seed 30 on fresh devices; category repeats retain the archived protocol.
The native `MarkorCreateFolder` generator uses host wall time for its folder
name, so that one argument varies despite the fixed seed. The aggregator checks
its exact native naming format and goal template, records each actual name in
`task_instance_comparison.native_wallclock_parameters`, and compares all other
arguments and task goals exactly. Native validators still score the actual name
requested in each run; no goal, score, task, or denominator is changed.
Greedy runs can produce identical scores, so the standard deviation may be zero.
Combine completed campaign summaries into a paper-results table with:

```bash
python -m repro.results_table .repro/jobs/CAMPAIGN_SESSION/results --output .repro/report
# Multiple campaign result directories can be supplied before --output.
# Add --watch inside tmux to refresh every minute until the campaigns stop.
```

The table is written as `summary.csv` and `summary.json`. Each benchmark remains
pending until its three-run summary is available; partial runs never receive an
average. Campaign failures are reported explicitly.
The bundled records also allow readers to recompute the published means and
sample standard deviations using Python 3.11+, without Docker, a GPU, or network
access:

```bash
python -m repro.verify_results repro/results/2026-12-10/receipts/manifest.json
# Write the independently recomputed table:
python -m repro.verify_results repro/results/2026-12-10/receipts/manifest.json --output .repro/verified-results
# Require all nine benchmarks / 27 complete runs (fails while a suite is pending):
python -m repro.verify_results repro/results/2026-12-10/receipts/manifest.json --require-complete
```

This recomputes metrics from the saved per-example correctness flags or native
validator scores, checking counts, repeated task instances and evaluation
settings, and each saved three-run summary. Reviewed agent action errors retain
the native harness's zero score and raw exception; all other exceptions block
aggregation. This does not rerun model inference or the Android validators. The bundle
includes static prediction records and Android task parameters, validator
outcomes, action traces, and preflight records. Screenshots remain in the full
local run outputs; trace screenshot paths and original server paths are retained
as provenance and are not needed to recompute the scores. The source archive's
checksum manifest covers these bundled files.

An interrupted Android-only coordinator can adopt its existing completed and
running jobs using `python -m repro.campaign --resume --output CAMPAIGN_RESULTS`
inside tmux, after stopping the old coordinator. It retains recorded image
identities and never starts duplicate runs or retries a failed model job.
Each invocation prints its tmux session and result
directory. The launcher records the image identity, exposes only the selected
GPU, and preserves logs under `.repro/logs/`. Inside the container that GPU is
`cuda:0`. APKs, SDK archives, and weights are cached under the ignored `.repro/`
directory. The emulator uses a separate, pinned Rocky Linux image. Its open-file limit is
fixed at 65,536: inheriting this server's limit above one billion stalls emulator
subprocess setup. Both services share a private
Docker network namespace on a dedicated IPv6-enabled bridge. The pinned modem
requires a non-loopback IPv6 interface even for its local `::1` connection.
The network is removed with the device. They publish no ADB, console, gRPC, or VNC ports. Every
Android job starts with its own emulator data; it does not attach to host devices.
The paired evaluation container mounts only that device's ephemeral console
token read-only. The token is kept in a private runtime directory, excluded
from results, and deleted during cleanup. This is required for emulator-console
commands such as SMS injection across the two containers.
Fresh-device startup has bounded checks and up to three attempts, with failed
boot logs retained. This handles intermittent startup stalls observed on the
development server. A watchdog warning alone does not reject a device: traced
cold boots recovered successfully after this warning. Readiness requires root
ADB, package-manager responses, the expected display size, and valid screenshots
in three consecutive checks. Unresponsive devices still fail the boot deadline.
Cold boots from the same workspace are serialized; ready devices can coexist.
One simultaneous audit startup crashed before readiness and was retried on a
fresh device. Its failed-boot logs are retained; no task had started.
The host freezes the Android launcher into each job directory so subsequent
workspace edits cannot change a running job; launcher checksums are retained.
Evaluation failures stop the job and are never silently
retried or removed from the results.

Category evaluation uses the archived run seeds 30, 31, and 32, one instance per
template, and the harness's normal complexity-dependent budgets. The task classes
use fixed arguments: each repeat is checked against the seed-30 task content.
The harness's internal per-episode RNG seed is recorded separately from those
semantic arguments. A `--tasks` filter instead runs one smoke pass.
Results retain validator outcomes, action traces, screenshots, exact task
parameters, and configuration. Infrastructure errors make the run incomplete
and block aggregate scoring; policy failures remain in the denominator.

The optional resident inference service also runs in Docker:

```bash
bash repro/run.sh serve
curl http://127.0.0.1:8027/health
```

Its port is published on host loopback only. Benchmark jobs load their own
evaluator so the service does not change the archived evaluation protocol.

## Frozen inputs and protocol

- `release.json`: model commit, prompt hash, upstream harness commit, seven
  dataset revisions, expected row counts, and paper reference scores.
- `requirements.lock`: resolved Python dependencies with package hashes.
- `bootstrap.lock`: fixed build installer version and wheel hash.
- `model-weights.lock.json`: published SHA-256 hashes of the four weight shards.
- `category_source.lock.json`: hashes of the recovered category adapter and
  harness in `paper_runtime/`; `historical_category.json` records their protocol.
- `category_tasks.json`: the recovered goals, semantic parameters, and step
  budgets for all 50 category tasks, including the repaired Schedule-view task.
- `sdk.lock.json`: exact SDK/emulator/system-image archives and harness tarball.
- `apks.lock.json`: the ten category APKs, SHA-256 hashes, package identifiers,
  versionCodes, and metadata read from the APK binaries.
- `android-world-assets.lock.json`: standard AndroidWorld APKs and map fixture.
- `comaps-assets.lock.json`: World and WorldCoasts maps, verified against the
  pinned APK's embedded manifest and installed before category onboarding.
- `Dockerfile.repro`: immutable Python base digest, with PyTorch and CUDA runtime
  wheels pinned in `requirements.lock`; the built image records
  installed Python and OS packages under `/opt/repro/`.

Publish a validated image by digest for the release. The OS package list is
recorded at build time; rebuilding against changing Debian repositories is not
a promise of byte-identical images.

Static evaluation calls the existing `eval/eval_*_aw.py` implementations with
the checkpoint's verified `appgen_system_prompt.txt`. It preserves their image
resizing, normalized-coordinate denominator of 1000, unguided greedy decoding,
220-token limit, and scoring behavior. Smoke runs are explicitly labeled and
cannot substitute for full runs. Dataset row counts are checked before scoring.
The dataset revisions come from this branch's existing AW7 suite definitions.
Only the pinned test-split Parquet files are downloaded; unrelated training
splits are excluded. If repository metadata requires missing train/validation
splits, the loader reads the same pinned Parquet files directly while retaining
the repository's feature definitions (including image decoding) and exact row
count checks. The standard AndroidWorld registry is checked for 116
templates before applying any smoke-test filter.

Both Android suites use the recovered `AndroidWorldQwen3VLAgent` and its shared
harness. The historical standard AndroidWorld run reporting 48.71% could not be
located. Its rerun therefore has a documented configuration, with equivalence
to that original run still unverified.

Category evaluation additionally uses the recovered repaired task definitions. It verifies the exact checkpoint prompt, uses the original
thought/action history text, a current screenshot, greedy decoding, 4096 tokens,
a 2,629,536-pixel cap, and the original 999-coordinate projection. Category episodes start
on the home screen; standard tasks retain their harness-defined start state. The archived parser's legacy fallbacks and three-repeat
back-button override are preserved. The release wrapper records traces and
checks ADB transport failures. `provision_category.sh` adapts the original
onboarding script's paths for the container; the task and adapter source files
are retained byte-for-byte and verified before execution.

## Issues identified during packaging

1. The Super Productivity APK reports versionCode **1804049000**. The paper's
   Table 6 lists **1804049**. The APK and existing CSV agree on 1804049000.
2. The My Expenses APK reports version **4.0.8**, matching the paper; the stale
   CSV entry 4.0.6.5 has been corrected.
3. The current MoTIF evaluator measures point-in-box accuracy and includes all
   1,344 rows in the denominator, including 79 rows without target boxes. The
   paper calls MoTIF step-level action accuracy. Preserve and audit this
   distinction before describing a rerun as an exact reproduction.
4. The submission branch lacks the home-screen start setting and the task
   repairs used in the category runs. The recovered `paper_runtime` supplies
   those versions, including the Schedule-view task that replaced the original
   Super Productivity filter task.
5. Original emulator snapshots were not committed. Category onboarding is
   reconstructed from the archived provisioning script and checked on-device.
   CoMaps' two overview maps are now pinned to the files in the APK manifest,
   with checksums verified again after transfer to the Android device.
6. Static scoring and the archived category parser contain permissive fallback
   behavior. This is recorded explicitly alongside the paper's strict-parser
   description; changing it would change the evaluated protocol.
   Recorded NewPipe episodes also show loading and network-error screens.
   Its native search validators inspect local search history and foreground app
   state; they do not require a successful remote search response. Containers
   pin app versions and local fixtures, but do not freeze external service
   responses or their effect on screenshots and model behavior.
7. The submission scripts' default system prompt differs from the checkpoint's
   exported prompt. This release records and uses the exported prompt. The
   original static-run prompt and invocation have not been verified, and the
   VWB score gaps above remain open reproduction questions.

## Checks

```bash
python -m unittest discover -s repro/tests -v
bash -n repro/run.sh repro/entrypoint.sh
```

The tests reject changed artifacts/prompts, partial results, duplicate tasks,
infrastructure failures, mismatched task instances, and changes in evaluation
configuration across repeated runs. The three-run checks also preserve fractional AndroidWorld validator credit and
reject mixed model configurations or incomplete per-example records.
Additional transport checks run with
`python -m unittest repro.tests_android repro.tests_wrapper` and `python -m unittest repro.tests_paper`
inside the image; `python -m unittest repro.tests_data` checks the dataset loader.
Tests do not validate model accuracy or
Android task execution; those require container smoke and full benchmark runs.
The separate `--audit_only` workflow exercises each task's setup, observation,
native validator, and cleanup twice on the same device. It records per-task
screenshots and failures in `audit-progress.json`, with a final `audit.json`.
Its baseline validator values are diagnostics: verification tasks may correctly
start in a satisfied state. Audit files never qualify as completed model runs.
The seed-30 `RecipeDeleteMultipleRecipesWithConstraint` instance also starts
satisfied: the archived generator selects black garlic but finds zero matching
recipes. It supplies 29 noise recipes. This native benchmark property is
documented in `results/2026-12-09/environment-validation/baseline-validator-notes.json`;
the task, seed, validator, and denominator are preserved.

Third-party AndroidWorld copyright notices are retained in `benchmark/` and the
image. APK provenance is recorded in `data/aw_category_apps.csv` and the locks.
The image build uses an allowlist context that excludes credentials, personal
run outputs, and unrelated working files.

## Standalone source package

For the complete AED training-and-evaluation release, use:

```bash
python -m training.release_export .repro/dist/aed-source.tar.gz
python -m training.release_export --verify .repro/dist/aed-source.tar.gz
```

Create a shareable source archive with only the evaluation code and reviewed
result records:

```bash
python -m repro.export .repro/dist/appgen-aaai27-source.tar.gz
python -m repro.export --verify .repro/dist/appgen-aaai27-source.tar.gz
```

The archive contains its own root README and per-file checksum manifest. It
excludes Git history, host caches, credentials, training modules, and
private run directories. Weights, datasets, SDK archives, and APKs are downloaded
from their pinned sources by the build and evaluation commands. The packaged
AndroidWorld notices are preserved. A source archive captures the current files;
it does not imply that pending evaluations have completed or that the release
has been published.
