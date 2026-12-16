# Local Qwen setup reviewer

`reviewer.py` is a custom LoopGT backend for the native `setup_reviewer`
role and the `single_peer` domain. The stock Codex agent is a separate backend.
This adapter validates the native launcher's stdin pointer to its own
`runs/<id>/prompt.md`, reads the complete role and task from that file, and uses two
OpenAI Responses calls to the locally deployed `Qwen3-4B-Q4_K_M` model
at `http://127.0.0.1:18092/v1`.

1. It reads the repository instructions, verifies the SHA-256 of the
   archived source PDF, extracts every page with Poppler, and sends the
   complete source to the model. It saves the model’s source-first notes
   in the native run directory before reading the contents of the unit.
2. It reads every file named by the native task, the source record, its
   documentation and the setup correspondence. It checks each recorded link
   against the PDF bytes over loopback, runs LoopGT selftest, and uses Lake to
   compile byte-identical copies of the unit’s native sources against the
   locally installed dependencies. The proof-assistant output and source
   checks accompany the full paper, first-pass notes, and unit files in the
   second model call. The model chooses the verdict.

The run directory holds both original model responses as Markdown, request
hashes, model identifiers, token use when supplied by the server, timestamps,
source and unit-file hashes, link checks, command output and the review
receipt. The adapter copies the raw second response into
`domains/single_peer/setup_review_agent.md` only if its format permits the
native pipeline to adjudicate it. Incomplete responses, contradictory
approvals and failed required checks retain the raw evidence. The adapter
cannot seal, repair a unit or produce a replacement verdict.

The archive hashes, model endpoint, and staged PDF path are pinned in the
script. The `--effort` option records the native launch label. The request
metadata records the actual generation limits. The dependency checkout
defaults to `gt-local` next to the native checkout. Other installations can
set `LOOPGT_LOCAL_LEAN_CACHE` to a pinned checkout and include that variable
in LoopGT's `LOOPGT_PASS_ENV` for the reviewer process. The local
Windows run uses junctions to the compiled libraries, with the whole build
and its outputs kept under its native run directory. The PDF URL must be
served independently at the address in the source record.

The second adapter, `reviewer_v2.py`, adds the manuscript's exact Section 2
LaTeX to the full PDF text in both model calls. Its source is the original
reproduction ZIP. The adapter checks the archive against its pinned hash and
sidecar, verifies both manuscript entries against the archive's `keep.csv`,
and checks that the archived PDF equals the PDF supplied to LoopGT. Each run
saves the verbatim passage and its hash, the TeX line numbers and the matching
PDF page range. For the pinned manuscript these are lines 46–96 and pages 1–3.
Installations with the archive outside the repository can pass
`LOOPGT_REPRO_ARCHIVE` through the native environment allowlist.

## Replaying the native setup review

Use the isolated staged LoopGT checkout as the current directory. In this
example it is `history/tmp/gt-paper-local` and the sibling `gt-local` provides
the pinned compiled Lean dependencies. The model and archived PDF endpoints
must already be running. Resolve the same Python executable and reviewer path
for installation and restoration. The registrar refuses to overwrite a
registry with other edits.

```powershell
$python = (Get-Command python.exe).Source
$toolsDir = (Resolve-Path '../../research/loopgt/native/qwen-review').Path
$registrar = Join-Path $toolsDir 'register_adapter.py'
$reviewer = Join-Path $toolsDir 'reviewer_v2.py'
& $python -B $registrar install $reviewer
if ($LASTEXITCODE) { throw 'Adapter installation failed' }
try {
  $env:LOOPGT_BACKEND = 'codex'
  $env:LOOPGT_BACKEND_SETUP_REVIEWER = 'qwen-source-review'
  $env:LOOPGT_MODEL = 'Qwen3-4B-Q4_K_M'
  $env:LOOPGT_EFFORT = 'low'
  $env:LOOPGT_PROTOCOL = 'openai-responses'
  $env:LOOPGT_BASE_URL = 'http://127.0.0.1:18092/v1'
  $env:NO_PROXY = '127.0.0.1,localhost,::1'
  & $python -B -X utf8 -m loopgt auto-paper single_peer --source notes/sources/single-peer-original.pdf --max-rounds 1 --permission auto --deliver commit --until calibrate
  $pipelineExit = $LASTEXITCODE
} finally {
  & $python -B $registrar restore $reviewer
  if ($LASTEXITCODE) { throw 'Adapter restoration failed' }
}
Write-Output "Native pipeline exit $pipelineExit"
```

The native pipeline can commit work to its disposable branch. For the first
comparison run, select `reviewer.py` in the same example. Study outcomes
depend on actual model output. The limits keep each setup review to one
round and define calibration as the last requested stage.

| File | SHA-256 used for these runs |
|---|---|
| `register_adapter.py` | `22f8d16d4f9f6db25206f408cef6dc2c9cafed718a0020d3ea5883ba5a0a388b` |
| `reviewer.py` | `776f948a7eeaca17a4282fd76c51be31e0770c0d977c9535a49f23e659252ba0` |
| `reviewer_v2.py` | `e42272ae2b90154bbb164479fb43eb58eee9ee36eabcd98e167e520f6eab2e5b` |
