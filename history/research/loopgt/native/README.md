# Single-peer in the LoopGT workflow

This overlay targets [LoopGT commit 95ec5d0d](https://github.com/VectorSSS/LoopGT/tree/95ec5d0d4c6f9212e0e62a8c4677a6049d6a2a7a). The upstream domain scaffold produced `single_peer`, and the claim scaffold produced `width_shrinkage`. The development source was the archived nine-page manuscript, SHA-256 `c183b6414a7d4d7de3c68f5a46ff4fba982457b0c449f2e216f455f7242cee11`.

## Reproduced outputs

| Native command | Observation |
|---|---|
| `freeze check` | All upstream frozen and sealed files passed their byte checks. |
| `audit single_peer` | Four declarations matched their statements: a nonempty witness, the quadratic optimum giving Eq. (3), the deterministic bound in Eq. (5), and the additional exact-arithmetic width comparison. The allowed axioms were `propext`, `Classical.choice`, and `Quot.sound`. |
| `calibrate single_peer --deliver none` | Three of three Setup targets proved. The controller found the proofs already closed and launched zero Prover runs. It counts the width theorem separately as a research claim. |
| `selftest single_peer`, `verify` | A checker parsed the pinned 405-row table as exact decimals and reproduced ten counts. The initial run rejected two false counts. The revised checker also rejects a missing count and a count encoded as a string. Separate tests exercised the table checksum, duplicate configuration IDs and mismatched feature counts. [Certificate verdicts](logs/retry/checker-coverage/forged.json) · [Input checks](logs/retry/checker-coverage/input-guards.json) |
| `levels`, `status` | The Setup and width claim have review level **draft**. The ledger records the width claim as **candidate / L1** and the recorded measurements as **evidence / L5**. No human signoff is recorded. |

[Machine audit](logs/audit.json) · [Native calibration report](logs/calibration.json) · [Valid certificate](logs/valid.json) · [Forged-certificate verdicts](logs/forged.json) · [Ledger](logs/ledger.json) · [Implementation counterexample](../evidence/width_boundary.json)

## Local replay

Run Git from `MastersThesis`. Use a fresh, disposable checkout with LF line endings. The upstream lock hashes file bytes. Choose a new destination when repeating the preparation.

```powershell
git -c core.autocrlf=false clone -c core.autocrlf=false https://github.com/VectorSSS/LoopGT.git history/tmp/gt-replay
git -C history/tmp/gt-replay checkout -B main 95ec5d0d4c6f9212e0e62a8c4677a6049d6a2a7a
```

The verified upstream working copy for this run was `history/tmp/gt-local/`. A separate `history/tmp/gt-paper-local/` was used for the whole-paper controller. The source clone remains in `history/tmp/loopgt-native-upstream-20261205/`. The installed Lean toolchain uses `leanprover/lean4:v4.36.0`. The original local dependency cache was `C:/work/学校/A.SPBU/paper/game-loop/LoopGT/.lake/packages`. We copied its pinned packages, including Mathlib at `fc4f59e577feb1a4956671bc04ac18aaaf8cd842`, into the isolated checkout. Do the following from `MastersThesis/history` to replay offline after cloning.

```powershell
robocopy 'C:/work/学校/A.SPBU/paper/game-loop/LoopGT/.lake/packages' 'tmp/gt-replay/.lake/packages' /E /MT:12 /R:1 /W:1 /NFL /NDL /NJH /NP /XJ
if ($LASTEXITCODE -ge 8) { throw 'Dependency copy failed' }
.\thesis-python.ps1 research/loopgt/native/replay.py tmp/gt-replay --prepare --out tmp/gt-replay-receipts
```

Preparation reads the original PDF from the thesis replication ZIP, copies the existing 405-row table, installs the domain overlay, rebuilds the native ledger index and commits only in the temporary LoopGT clone. For the prepared `tmp/gt-local` checkout, omit `--prepare`. The private paper's source record points to a loopback URL. To open it during review, the local operator can serve only `notes/sources` from the isolated checkout with `python -m http.server 8764 --bind 127.0.0.1 --directory notes/sources`.

## Whole-paper controller

The complete unattended controller calls a coding agent for the Setup review, even when all the proofs are already present. We invoked it on the isolated `gt-paper-local` clone with local-only delivery and an OpenAI Responses endpoint on `127.0.0.1:11434`. The first reviewer failed to start its Codex app server inside the shell sandbox. The second started outside that sandbox, repeatedly failed to connect to the loopback endpoint and was stopped after roughly four and a half minutes. The controller recorded the failed role and exited 2. Independent host probes returned connection refused on ports 11434, 1234 and 8080. See [both native run records](logs/auto-paper.json). No pull request was created. The setup review, automatic seal and later unattended research stages are separate from the completed machine calibration above.

The December 5 retry located the existing local Qwen service on port 18090. A Codex follow-up request needed 16,445 tokens, exceeding its 16,384-token slot. A second local instance of the same `Qwen3-4B-Q4_K_M` model provided a 65,536-token slot on port 18092. For the stock Codex backend, use these settings in the isolated checkout while that service and the pinned source URL are available.

```powershell
$env:LOOPGT_BACKEND = 'codex'
$env:LOOPGT_PROTOCOL = 'openai-responses'
$env:LOOPGT_BASE_URL = 'http://127.0.0.1:18092/v1'
$env:LOOPGT_MODEL = 'Qwen3-4B-Q4_K_M'
$env:NO_PROXY = '127.0.0.1,localhost'
python -B -m loopgt auto-paper single_peer --source notes/sources/single-peer-original.pdf --until calibrate --deliver commit --max-rounds 1 --permission auto
```

The manual alternative is LoopGT's [gated review](https://github.com/VectorSSS/LoopGT/blob/95ec5d0d4c6f9212e0e62a8c4677a6049d6a2a7a/docs/review_modes.md). The owner compares the formulas and domain assumptions with the frozen development source, checks each item in the supplied Setup checklist and decides whether the specification can be human-frozen.

## Local review of the revised domain

On disposable commit `cf835bd`, the native controller launched a custom, local Qwen reviewer twice. Both runs used the archived nine-page PDF, the same eleven files under review, and the same model. Each independently ran the fixture tests and compiled the Lean module. The review target was the archived manuscript. The revised manuscript linked from the thesis index reports the findings of these checks. [Adapter and replay instructions](qwen-review/README.md)

| Input to reviewer | Result |
|---|---|
| Original PDF text | The model misread the ridge penalty and asked for an already implemented scoring rule. Its final `APPROVE` contradicted its required change, so the adapter rejected the report. [First review](logs/retry/20261205T095459Z-setup_reviewer-qwen-source-review-b370/model-review.md) |
| Same PDF with the original LaTeX for Section 2 | The initial notes recovered the penalty and width formulas, but generalized the panel size incorrectly. The final review asked for five conditions or definitions already present and placed prose after its `REVISE` heading. The adapter reported failure. [Second review](logs/retry/20261205T100522Z-setup_reviewer-qwen-source-review-3a7b/model-review.md) · [Native receipt](logs/retry/20261205T100522Z-setup_reviewer-qwen-source-review-3a7b/run.json) |

The whole-paper controller stopped at Setup review. Neither run yielded a seal. Setup and the separate width claim still have level `draft`. A fresh domain audit on the reviewed revision returned `proved` for all four declarations. [Controller attempts](logs/retry/controller-attempts.json) · [Final review levels](logs/retry/after-review/levels.json) · [Source comparison](logs/retry/review-crosscheck.md) · [Final audit](logs/retry/after-review/audit.json) · [Recomputed counts](logs/retry/checker-coverage/valid.json)

