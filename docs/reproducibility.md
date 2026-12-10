# Paper and checkpoint provenance

The release targets the supplied combined SRXGUI_AAAI_2027_.pdf, SHA-256 8f87bd575d3cbe98e31652ad001d33ffa10a2f2796f5569ca4505104f8a53ab9. Its title, Table 1, main transfer claims, and same-category score match the separate main submission, SHA-256 8d8764e7382981e630807793385ace68e8e26cf8a893b842fef335cc18e215ff. The combined version fixes appendix cross-references and adds curriculum-selection and behavioral-efficiency Tables 11 and 12. The separate supplement, SHA-256 fe5dfb17d51e95541cb79c4f3a63f2174a9a90d989bb0dfa6b8570056f44d771, already describes the same SFT composition and eight-H200 AED recipe and ends after the reward ablation. Selection is based on content and table coverage. Owner confirmation of the official final PDF remains open.

Tables 1 and 7 are the real-world release targets. They compare the Qwen3 base, SFT, AED and named external GUI-agent baselines. Table 7 includes Code2World and spans ten categories. Table 2 is a separate visual fidelity study, and Figure 3 measures training dynamics. Table 9 gives SFT counts, Table 10 compares reward, Table 11 compares replay selectors, and Table 12 reports behavioral efficiency.

## Training evidence

- The published arm E sidecars identify the immutable base, 2,768 navigation rows, 400 action-only grounding rows and 420 repeated completion rows. The split has 1,912 images and 3,168 unique semantic examples. Arm E selected zero AMEX examples. [Initializer candidate and sidecars](https://huggingface.co/namhokaist/appgen-qwen3-vl-8b-sft-ngc-amex-avariant-E-ngc-lr2p5e7-1ep/tree/6cdf0aa413850771f9a6f4c4da38f53d9d060f1c)
- The SFT sidecars report bfloat16, FlashAttention, frozen vision and aligner, full language-model/head training, 8,192 tokens, 2,629,536 max pixels, no packing, seed 42, a cosine schedule with 5% warmup, AdamW at 2.5e-7, and 113 updates. The historical training JSON SHA-256 is 8890e2fe596e4d78714ce4309f2a59ed9632dd5d656f758c8dc4608d46a9c6bc. The reconstructed optimizer follows recorded group boundaries and sizes. The original optimizer plugin and software image were unavailable.
- The SFT prompt is 2,431 bytes. The GRPO and evaluation prompt is 3,702 bytes. Swift uses qwen3_vl and default assistant-target loss scaling. Navigation and completion rows use one current screenshot, inline action history, reasoning and one mobile_use call. Grounding rows use only the direct instruction and tool call. AppGen training uses the historical normalized 1000 conversion. Android evaluation retains the frozen 999 projection.
- Appendix A.3 and the v32r11 renderer give the training shape. Eight H200s, four proposals, 32 task rows, eight rollouts per group, score-only rounds 1–3, 100 trainer rounds, learning rate 5e-7, one PPO epoch, frozen-reference KL coefficient 0.05, and PBRS with alpha 0.5 and gamma 1. Binary verified completion yields a task score of 4p(1−p). The replay range is 0.5–0.7 with gradient support threshold 0.01. Historical settings used here include TP 2, temperature 0.7, 256 response tokens, 25 actions, 8192 prompt tokens, ten-step saves and five-step validation. The v32r12 settings and exact consumed environment order remain unverified.
- The released sidecar identifies global_step_100/actor and prompt SHA-256 59ac91119c8b6f2aa92395b6a8507f5a6a82e407799b5104a7d3b82368f8caba. Appendix A.3 specifies step 100 for paper evaluations. New-only rounds may skip policy updates. The export leaves its launch-manifest hash null and its GRPO training contract empty. A receipt binding the exact initializer and inputs to v32r12 remains unavailable. [Released checkpoint](https://huggingface.co/luca0621/appgen-qwen3-uedgrpo-ngc-amex-pbrs-v32r12-step100/tree/58be2eec39b1f31291347b9153e55d7ccec91b5d)

## Dependency matrix

| Stack | Construction |
| --- | --- |
| Generation | Digest-pinned Debian Python 3.12, PyPI hashes, Playwright 1.55.0 with its Chromium revision |
| SFT | Digest-pinned CUDA 12.8.1 cuDNN devel, Ubuntu 24.04 Python 3.12, PyTorch 2.8.0, FlashAttention 2.8.3.post1 for torch 2.8/cp312/C++11 ABI, Transformers 4.57.3, ms-swift 3.12.6, DeepSpeed 0.18.2 |
| GRPO | Same CUDA base, pinned verl-agent 20bd331bdbc9026a5668e11362178e10ab7400c8, PyTorch 2.8.0, vLLM 0.11.0, matching FlashAttention, Transformers 4.57.3, generation dependencies enabled |
| Checkpoint evaluation | Independent evaluation and emulator images and locks |

Python lock files carry package hashes. System package indexes and the Playwright CDN still affect the build. Use a driver supporting CUDA 12.8 for the training images. Historical image digests and driver/NCCL versions remain unverified.

## Source export

```bash
python -m training.release_export /tmp/aed-source.tar.gz
python -m training.release_export --verify /tmp/aed-source.tar.gz
```

The exporter checks evaluated runtime and result files against the preserved
`repro/evaluation_source_manifest.json` and includes the explicit training
allowlist. Only the root README and evaluation README may change without
changing that historical evaluation snapshot. `SOURCE_MANIFEST.json` records
the combined training-and-evaluation source. An extracted combined archive can
be exported again with the same command. Private coordination records, runtime
outputs, credentials, and data and model payloads stay outside the archive.
