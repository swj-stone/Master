"""A two-pass localhost Qwen backend for LoopGT's native SinglePeer setup review."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import urlsplit
from zipfile import ZipFile


MODEL = "Qwen3-4B-Q4_K_M"
API = "http://127.0.0.1:18092/v1"
SOURCE = "notes/sources/single-peer-original.pdf"
PIN = "c183b6414a7d4d7de3c68f5a46ff4fba982457b0c449f2e216f455f7242cee11"
DOMAIN = "domains/single_peer"
MODULE = "LoopGT.Domains.SinglePeer"
REVIEW = DOMAIN + "/setup_review_agent.md"
ARCHIVE = "single-peer-paper-56f47fa.zip"
ARCHIVE_PIN = "bb87ec4ee134da9f260577d681fd9e11bf78f852b1596ffa8344587ef30e0865"
TEX_PIN = "cc06c6111cf54b14fb9a7537e2e44e28495a08ff286ea87157b587ee29ed5d65"


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def with_latex(root, run, pdf, text):
    explicit = os.environ.get("LOOPGT_REPRO_ARCHIVE")
    archive = Path(explicit).resolve() if explicit else next(
        (p / "packages" / ARCHIVE for p in root.parents if (p / "packages" / ARCHIVE).is_file()), None)
    if archive is None:
        raise ValueError("Cannot find the original reproduction archive; set LOOPGT_REPRO_ARCHIVE")
    with archive.open("rb") as f:
        actual_sha = hashlib.file_digest(f, "sha256").hexdigest()
    if actual_sha != ARCHIVE_PIN or archive.with_name(archive.name + ".sha256").read_text().split()[0] != actual_sha:
        raise ValueError("The original reproduction ZIP or its sidecar failed the pin check")
    tex_entry = "paper/minpi-lowdim/main.tex"
    pdf_entry = "paper/minpi-lowdim/main.pdf"
    with ZipFile(archive) as z:
        manifest = z.read("history/research/single_reproduction/keep.csv")
        keep = {row["path"]: row for row in csv.DictReader(io.StringIO(manifest.decode("utf-8-sig")))}
        tex = z.read("history/" + tex_entry)
        archived_pdf = z.read("history/" + pdf_entry)
    for entry, data, expected in ((tex_entry, tex, TEX_PIN), (pdf_entry, archived_pdf, PIN)):
        if int(keep[entry]["bytes"]) != len(data) or keep[entry]["sha256"] != digest(data) or digest(data) != expected:
            raise ValueError(f"Archive member disagrees with its independent pin or keep.csv: {entry}")
    if archived_pdf != pdf:
        raise ValueError("The staged PDF is not the PDF paired with this TeX manuscript")
    original = tex.decode("utf-8")
    start = original.index(r"\section{Sampled single-peer feature selection}")
    stop = original.index(r"\section{Experimental design}", start)
    section = original[start:stop]
    pages = text.split("\f")
    first_page = next(i for i, page in enumerate(pages, 1)
                      if re.search(r"(?im)^\s*2\s+Sampled single-peer feature selection\s*$", page))
    last_page = next(i for i, page in enumerate(pages, 1)
                     if re.search(r"(?im)^\s*3\s+Experimental design\s*$", page))
    source_info = {"archive": archive.name, "archive_sha256": actual_sha, "internal_keep_sha256": digest(manifest),
                   "pdf_entry": pdf_entry, "archived_pdf_sha256": PIN, "tex_entry": tex_entry,
                   "original_tex_sha256": TEX_PIN, "pdf_pages": [first_page, last_page],
                   "section_verbatim_sha256": digest(section.encode("utf-8")),
                   "tex_first_line": original.count("\n", 0, start) + 1, "tex_last_line": original.count("\n", 0, stop)}
    save(run / "source-formula-provenance.json", source_info)
    save(run / "source-section-2.tex", section)
    paired_text = (text + f"\n\nOriginal typesetting source for Section 2 (PDF pages {first_page}–{last_page}). "
                   "Read mathematical notation from this verbatim passage alongside the PDF text. The TeX "
                   "and PDF are paired in the same verified manuscript archive.\n\n" + section)
    return paired_text, source_info


def save(path, value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(value.encode("utf-8"))
    tmp.replace(path)


def contained(root, name):
    path = (root / name).resolve()
    path.relative_to(root)
    return path


def command(args, root, env=None, timeout=240):
    then = time.monotonic()
    try:
        output = subprocess.run(args, cwd=root, capture_output=True, timeout=timeout,
                                encoding="utf-8", errors="replace", env=env, check=False)
        code, out, err = output.returncode, output.stdout, output.stderr
    except (subprocess.TimeoutExpired, OSError) as error:
        code, out, err = None, "", f"{type(error).__name__}: {error}"
    return {"command": args, "working_directory": str(root), "exit": code, "stdout": out,
            "stderr": err, "elapsed_seconds": round(time.monotonic() - then, 2)}


def source_link(url, expected):
    entry = {"url": url}
    try:
        parsed = urlsplit(url)
        if (parsed.scheme, parsed.hostname, parsed.port, parsed.path) != (
                "http", "127.0.0.1", 8764, "/single-peer-original.pdf") or parsed.query or parsed.fragment or parsed.username:
            raise ValueError("Source URL outside the local review allowlist")
        with_http = http.client.HTTPConnection("127.0.0.1", 8764, timeout=10)
        try:
            with_http.request("GET", parsed.path)
            response = with_http.getresponse()
            data = response.read(5_000_000)
            entry.update(status=response.status, bytes=len(data), sha256=digest(data),
                         identical_to_read_PDF=(data == expected), redirect=response.getheader("Location"))
        finally:
            with_http.close()
    except (OSError, ValueError, http.client.HTTPException) as error:
        entry["error"] = str(error)
    return entry


def inference(run, phase, instructions, document, max_tokens):
    started = utc()
    req = {"model": MODEL, "instructions": instructions, "input": document,
           "temperature": 0.15, "max_output_tokens": max_tokens, "stream": False}
    raw = json.dumps(req, ensure_ascii=False).encode("utf-8")
    header = {"phase": phase, "started_utc": started, "model_requested": MODEL,
              "endpoint": API + "/responses", "request_sha256": digest(raw),
              "input_characters": len(instructions) + len(document), "max_output_tokens": max_tokens}
    save(run / f"{phase}-metadata.json", header)
    print(f"{started} requesting {phase}", flush=True)
    conn = http.client.HTTPConnection("127.0.0.1", 18092, timeout=1800)
    try:
        conn.request("POST", "/v1/responses", raw, {"Content-Type": "application/json"})
        response = conn.getresponse()
        payload = json.loads(response.read())
        header.update(http_status=response.status, ended_utc=utc(), status=payload.get("status"),
                      response_id=payload.get("id"), model_returned=payload.get("model"),
                      usage=payload.get("usage"), incomplete_details=payload.get("incomplete_details"))
        save(run / f"{phase}-metadata.json", header)
        if response.status != 200:
            raise ValueError(f"Model returned HTTP {response.status}: {str(payload.get('error'))[:400]}")
        fragments = [c["text"] for item in payload.get("output", []) if item.get("type") == "message"
                     for c in item.get("content", []) if c.get("type") == "output_text"]
        output = "".join(fragments)
        save(run / f"{phase}.md", output)
        if payload.get("status") != "completed" or not output.strip():
            raise ValueError(f"Incomplete {phase}; see raw output and model metadata")
        return output
    finally:
        conn.close()


def fragments(prompt):
    _, title, unit = prompt.rpartition("# Unit under review")
    if not title or "`single_peer`, which consists of exactly these files:" not in unit:
        raise ValueError("Expected a SinglePeer Setup role's unit manifest")
    names = re.findall(r"^\*\s+`([^`]+)`\s*$", unit, flags=re.MULTILINE)
    if not names or len(set(names)) != len(names):
        raise ValueError("Empty or ambiguous native unit file list")
    for name in names:
        if not (name.startswith(DOMAIN + "/") or name.startswith("lean/LoopGT/Domains/SinglePeer/")):
            raise ValueError(f"Unexpected unit file {name}")
    return names


def bundle(root, names):
    contents, pins = [], {}
    for name in names:
        raw = contained(root, name).read_bytes()
        pins[name] = digest(raw)
        contents.append(f"\n===== {name} =====\n" + raw.decode("utf-8-sig"))
    return "\n".join(contents), pins


def native_prompt(root, run, stdin):
    relative = run.relative_to(root).as_posix()
    pointer = (f"Read the file {relative}/prompt.md and carry out the "
               f"instructions in it. Your run directory is {relative}/.")
    saved = (run / "prompt.md").read_text(encoding="utf-8")
    if stdin.strip() != pointer and stdin.strip() != saved.strip():
        raise ValueError("Standard input does not identify this run's native prompt")
    return saved


def checks(root, run):
    cache = Path(os.environ.get("LOOPGT_LOCAL_LEAN_CACHE") or root.parent / "gt-local").resolve()
    env = os.environ.copy()
    env.update(PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", LOOPGT_ROOT=str(root))
    test = command([sys.executable, "-B", "-m", "loopgt", "selftest", "single_peer"], root, env)
    # Compile the native sources in a run-local Lake package. The dependencies
    # are exposed as compiled modules under this package's library path.
    build = run / "lake-workspace"
    build.mkdir()
    shutil.copytree(root / "lean", build / "lean")
    for name in ["lean-toolchain", "lake-manifest.json"]:
        if (root / name).read_bytes() != (cache / name).read_bytes():
            raise ValueError(f"Source and dependency-cache pins differ: {name}")
    shutil.copy2(root / "lean-toolchain", build / "lean-toolchain")
    (build / "lakefile.toml").write_text(
        'name = "LoopGT"\n[leanOptions]\nautoImplicit = false\n'
        '[[lean_lib]]\nname = "LoopGT"\nsrcDir = "lean"\n', encoding="utf-8")
    packages = cache / ".lake/packages"
    search = build / ".lake/build/lib/lean"
    search.mkdir(parents=True)
    for package in sorted(packages.iterdir()):
        library = package / ".lake/build/lib/lean"
        if not library.is_dir():
            continue
        for source in library.iterdir():
            target = search / source.name
            if target.exists():
                continue
            if source.is_dir() and os.name == "nt":
                import _winapi
                _winapi.CreateJunction(str(source), str(target))
            elif source.is_dir():
                target.symlink_to(source, target_is_directory=True)
            elif source.is_file():
                os.link(source, target)
    env["LAKE_NO_CACHE"] = "1"
    lean = command(["lake", "--no-cache", "build", MODULE], build, env, timeout=360)
    return {"selftest": test, "lake_build": lean, "dependency_cache": str(cache),
            "build_scope": "Native Lean sources copied byte-for-byte to private Lake workspace; compiled libraries from pinned packages exposed by filesystem links."}


def validate_report(report, diagnostics, sources_ok):
    lines = report.strip().splitlines()
    if not lines or lines[-1] not in {"VERDICT: APPROVE", "VERDICT: REVISE"}:
        raise ValueError("Missing exact final native verdict")
    if sum(line.strip() in {"VERDICT: APPROVE", "VERDICT: REVISE"} for line in lines) != 1:
        raise ValueError("Ambiguous verdict")
    required = ["Required changes", "Suggestions", "Open choices", "Doubts for a human"]
    sections = {}
    for name in required:
        match = re.search(r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?" + name + r"\s*:?(?:\*\*)?\s*$", report)
        if not match:
            raise ValueError(f"Missing required review section: {name}")
        sections[name] = match
    if report.count("|") < 16:
        raise ValueError("Required review tables not present")
    items = report[sections["Required changes"].end():sections["Suggestions"].start()].strip()
    if lines[-1] == "VERDICT: REVISE" and not re.search(r"\d+[.)]\s+\[(setup|statement|checker|fixture|wording|proof)\]", items):
        raise ValueError("REVISE supplies no structured required change")
    if lines[-1] == "VERDICT: REVISE" and "Done when:" not in items:
        raise ValueError("Required change has no checkable completion condition")
    if lines[-1] == "VERDICT: APPROVE" and not re.fullmatch(r"(?i)(?:[-*]\s+)?(?:\*\*)?none(?:\*\*)?\.?", items):
        raise ValueError("APPROVE conflicts with its Required changes section; raw response retained")
    if lines[-1] == "VERDICT: APPROVE" and (not sources_ok or any(diagnostics[k]["exit"] != 0 for k in ("selftest", "lake_build"))):
        raise ValueError("Refusing to install an approval with failed source verification or commands; the raw review is retained")
    return lines[-1]


def main(args):
    if args.base_url.rstrip("/") != API or args.model != MODEL:
        raise ValueError("Only the locally verified endpoint and model may be used")
    if os.environ.get("LOOPGT_ROLE") != "setup_reviewer":
        raise ValueError("The native setup_reviewer role is required")
    root = Path(os.environ.get("LOOPGT_ROOT") or ".").resolve()
    run = (root / os.environ["LOOPGT_RUN_DIR"]).resolve()
    run.relative_to(root / "runs")
    rules = (root / "AGENTS.md").read_text(encoding="utf-8")
    prompt = native_prompt(root, run, sys.stdin.buffer.read().decode("utf-8-sig"))
    if f"Source: {SOURCE}" not in prompt or "# Role: Setup Reviewer" not in prompt:
        raise ValueError("Unrecognized native source or role")
    if (run / "source-first.md").exists():
        raise ValueError("This run already has source-first notes")
    names = fragments(prompt)
    receipt = {"backend": "local-qwen-setup-reviewer/2.0", "protocol": "openai-responses",
               "started_utc": utc(), "model": MODEL, "endpoint": API, "run": str(run),
               "requested_effort_label_only": args.effort, "prompt_sha256": digest(prompt.encode("utf-8")),
               "source": SOURCE, "unit_files_in_native_task": names}
    save(run / "local-review-receipt.json", receipt)
    pdf = contained(root, SOURCE).read_bytes()
    if digest(pdf) != PIN:
        raise ValueError("Archived PDF pin mismatch")
    extractor = command(["pdftotext", "-layout", "-enc", "UTF-8", SOURCE, "-"], root)
    paper = extractor["stdout"]
    if extractor["exit"] != 0 or not paper.strip():
        raise ValueError(f"Could not read the pinned source PDF: {extractor['stderr']}")
    if len(paper) > 90_000:
        raise ValueError("Document exceeds this adapter's reviewed input bounds")
    receipt.update(source_sha256=digest(pdf), source_bytes=len(pdf), source_text_characters=len(paper),
                   extracted_nonempty_pages=sum(bool(page.strip()) for page in paper.split("\f")))
    paper, receipt["paired_section_2"] = with_latex(root, run, pdf, paper)
    save(run / "local-review-receipt.json", receipt)
    first = inference(run, "source-first", rules + "\n" + prompt,
                      "Carry out step 1 only. Your whole response is saved as your independent first-pass notes. "
                      "Only the text of the pinned source is available. Cite page/equation or exact passages; "
                      "mark extraction ambiguities and do not infer content from the file names.\n\n" + paper, 1600)
    extra = [DOMAIN + "/sources.json", DOMAIN + "/setup_review.md", "docs/source_records.md"]
    material, pins = bundle(root, list(dict.fromkeys(names + extra)))
    records = json.loads((root / extra[0]).read_text(encoding="utf-8"))["sources"]
    checksums = []
    for record in records:
        links = [source_link(url, pdf) for url in record.get("links", [])]
        record_pins = re.findall(r"\b[0-9a-fA-F]{64}\b", record.get("note", ""))
        checksums.append({"title": record.get("title"), "links": links, "pins_in_record": record_pins,
                          "record_pin_matches_read_source": PIN in record_pins})
    save(run / "source-verification.json", checksums)
    print(f"{utc()} running native checks", flush=True)
    diagnostics = checks(root, run)
    save(run / "commands.json", diagnostics)
    sources_ok = bool(checksums) and all(rec["record_pin_matches_read_source"] and rec["links"] and all(
        link.get("status") == 200 and link.get("identical_to_read_PDF") for link in rec["links"]) for rec in checksums)
    paper_and_unit = ("Source manuscript, complete PDF text:\n" + paper + "\nSaved first-pass notes:\n" + first +
                      "\nNative unit and sources record:\n" + material + "\nSource URL/pin checks:\n" +
                      json.dumps(checksums, ensure_ascii=False) + "\nActual command outputs:\n" +
                      json.dumps(diagnostics, ensure_ascii=False))
    if len(paper_and_unit) + len(rules) + len(prompt) > 160_000:
        raise ValueError("Review inputs exceed the context guard; no inputs were truncated")
    receipt.update(unit_sha256=pins, sources_verified=sources_ok)
    save(run / "local-review-receipt.json", receipt)
    report = inference(run, "model-review", rules + "\n" + prompt,
                       "Carry out steps 2–7 using the supplied evidence. Return exactly the full Markdown "
                       "review required by step 7, with every required table and section. Number each "
                       "required change exactly as in the role, including Done when:. Derive the verdict "
                       "independently and place it on the final line. Do not issue shell commands.\n\n" +
                       paper_and_unit, 4200)
    verdict = validate_report(report, diagnostics, sources_ok)
    review = contained(root, REVIEW)
    if review.exists():
        raise ValueError("Native review file already exists; the generated review remains in the run")
    save(review, report)
    receipt.update(ended_utc=utc(), verdict=verdict, review_sha256=digest(report.encode("utf-8")),
                   review_relative_path=REVIEW)
    save(run / "local-review-receipt.json", receipt)
    print(f"{verdict}\nReview: {REVIEW}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="local-qwen-setup-reviewer 2.0")
    parser.add_argument("--base-url", default=API)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--effort", default="high", help="Recorded LoopGT label; sampling settings are fixed.")
    main(parser.parse_args())
