"""Build a separate anonymous ICML 2027 review draft without editing the linked papers.

Save the official style archive at tmp/ref-style/icml2027.zip or pass --style.
Run with this project's Python and TeX Live, Poppler and latexmk on PATH.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

PROJECT = Path(__file__).resolve().parents[1]
PAPER = PROJECT / "paper"
OUT = PROJECT / "tmp" / "ref-style"
URL = "https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip"
DIGEST = "c0e73471172b87e63511fb402efa7aa705fe485942c206648d670304a63d8f31"
INPUTS = re.compile(r"\\input\{([\w.-]+)\}")
IMAGES = re.compile(r"(\\includegraphics(?:\[[^]]*\])?\{)([\w.-]+)\}")
LABELS = re.compile(r"(\\(?:label|ref|eqref|pageref|autoref)\{)([^{}]+)\}")


def load_style(path):
    if not path.is_file():
        raise FileNotFoundError(f"Save {URL} to {path} first.")
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(
            "Expected official ICML 2027 template version 2 of 2026-12-02."
        )
    with ZipFile(path) as style:
        for name in [
            "icml2027.sty",
            "icml2027.bst",
            "algorithmic.sty",
            "algorithm.sty",
            "fancyhdr.sty",
        ]:
            (OUT / name).write_bytes(style.read(name))


def expand(s):
    def include(m):
        name = m[1] if m[1].endswith(".tex") else m[1] + ".tex"
        return expand((PAPER / name).read_text(encoding="utf-8").rstrip())

    return INPUTS.sub(include, s)


def image(m):
    # Preserve the original curves, avoiding TrueType subsets in the review PDF.
    key = Path(m[2]).stem
    source = PAPER / f"{key}.pdf"
    target = OUT / f"{key}.png"
    if not source.exists():
        shutil.copyfile(PAPER / target.name, target)
    else:
        subprocess.run(
            ["pdftoppm", "-r", "600", "-png", "-singlefile", str(source), key],
            cwd=OUT,
            check=True,
        )
    return m[1] + target.name + "}"


def narrow(match):
    """Wrap formulae at definition boundaries without changing equation numbers."""
    expr = match[1].strip()
    label = re.search(r"\\label\{eq:([\w-]+)\}", expr)
    if not label:
        return match[0]
    body = expr.replace(label[0], "").strip()
    name = label[1]
    if name in {"front", "commit", "stable", "power", "pair"}:
        body = body.replace(r"\qquad", r"\\", 2 if name == "power" else 1)
        if name == "stable":
            body = body.replace(r"\quad\text{for }", r"\\ \text{for }")
    elif name == "quota":
        body = body.replace(r"=\sum", r"\\ =\sum", 1)
    elif name == "certificate":
        body = body.replace(r"\max_", r"\\ \max_", 1)
    elif name == "parts":
        body = body.replace(r"\underbrace", r"\\ \underbrace", 1)
        body = body.replace(r"}}+", r"}}\\ +")
    else:
        return match[0]
    return (
        "\\begin{equation}\n\\begin{gathered}\n"
        + body
        + "\n\\end{gathered}"
        + label[0]
        + "\n\\end{equation}"
    )


def typeset(main):
    main = re.sub(
        r"\\begin\{equation\}(.*?)\\end\{equation\}", narrow, main, flags=re.S
    )
    # Unnumbered two-line displays in the proofs of Theorems 1 and 2.
    for key, cut in [
        (r"\max_{i\in B}", r"=-\sum"),
        (r"u_{\{i\}}=u_N", r"\qquad" + "\n"),
    ]:

        def wrap(m):
            if key not in m[1] or cut not in m[1]:
                return m[0]
            body = m[1].replace(cut, r"\\ " + cut.replace(r"\qquad", ""))
            return r"\[\begin{gathered}" + body + r"\end{gathered}\]"

        main = re.sub(r"\\\[(.*?)\\\]", wrap, main, flags=re.S)
    # The example template uses the original algorithmic package.
    main = main.replace(r"\Return", r"\textbf{return}")
    main = re.sub(
        r"\\(?:ForAll|For|EndFor|State|Require)\b", lambda m: m[0].upper(), main
    )
    for k in ("figure", "table", "algorithm"):
        main = re.sub(
            r"\\begin\{" + k + r"\}(?:\[[^]]*\])?",
            lambda m: r"\begin{" + k + "*}[!t]",
            main,
        )
        main = main.replace(r"\end{" + k + "}", r"\end{" + k + "*}")
    # Keep the short discussion with the last figures in the two-column layout.
    main = main.replace(r"\section{Discussion}", r"\newpage\section{Discussion}")
    return main


def prefix_labels(text, labels):
    return LABELS.sub(
        lambda m: m[1] + "appendix:" + m[2] + "}" if m[2] in labels else m[0], text
    )


def appendix(main):
    raw = (PAPER / "supplement.tex").read_text(encoding="utf8")
    append = expand(raw.split(r"\appendix", 1)[1].split(r"\end{document}", 1)[0])
    # Preserve S1, S2, ... numbering without sharing hyperref destinations.
    preface = r"""
\clearpage
\appendix
\onecolumn
\setcounter{equation}{0}
\setcounter{theorem}{0}
\setcounter{table}{0}
\setcounter{figure}{0}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\theHequation}{app.\arabic{equation}}
\renewcommand{\theHtheorem}{app.\arabic{theorem}}
\renewcommand{\theHtable}{app.\arabic{table}}
\renewcommand{\theHfigure}{app.\arabic{figure}}
"""
    labels = set(re.findall(r"\\label\{([^}]+)\}", append))
    # A key shared by the two standalone documents refers to the local item.
    local = set(re.findall(r"\\label\{([^}]+)\}", main))
    return prefix_labels(main, labels - local) + preface + prefix_labels(append, labels)


def check_anonymous(text):
    """Derive the identity check from the source rather than publishing names in code."""
    source = (PAPER / "main.tex").read_text(encoding="utf8")
    author = source.split(r"\author{", 1)[1].split(r"\begin{document}", 1)[0]
    lines = author.split(r"\\")
    names = lines[0].split(r"\thanks", 1)[0].split(r"\&")
    domains = re.findall(r"@([\w.-]+)", author)
    if len(lines) < 2 or not names or not domains:
        raise ValueError("Verify the source author block before anonymizing.")
    tokens = [*names, lines[1], *domains, "AUTHORERR"]
    compact = re.sub(r"\s+", "", text.casefold())
    if any(re.sub(r"\s+", "", t.casefold()) in compact for t in tokens):
        raise ValueError("Check anonymous draft for identifying information.")


def article(preview):
    raw = (PAPER / "main.tex").read_text(encoding="utf8")
    title = re.search(r"\\title\{([^{}]+)\}", raw)[1].replace(r"\\", "")
    title = " ".join(title.split())
    macros = raw[raw.index(r"\makeatletter") : raw.index(r"\title{")]
    start = (
        r"""
\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage{microtype,graphicx,booktabs}
\usepackage{hyperref}
\newcommand{\theHalgorithm}{\arabic{algorithm}}
\usepackage{icml2027}
\usepackage{amsmath,amssymb,mathtools,amsthm,placeins}
\newtheorem{theorem}{Theorem}
"""
        + macros
        + r"""
\icmltitlerunning{PAPERTITLE}
\begin{document}
\twocolumn[
\icmltitle{PAPERTITLE}
\begin{icmlauthorlist}
\icmlauthor{Anonymous Authors}{anon}
\end{icmlauthorlist}
\icmlaffiliation{anon}{Anonymous Institution}
\icmlcorrespondingauthor{Anonymous Author}{anon.email@domain.com}
\icmlkeywords{Feature selection, minimax regret, power indices}
\vskip 0.3in
]
\printAffiliationsAndNotice{}
"""
    )
    main = raw[raw.index(r"\begin{abstract}") : raw.index(r"\bibliographystyle{")]
    declarations = r"\input{declarations}"
    if not preview and declarations not in main:
        raise ValueError(
            "Include declarations before the bibliography or use --preview."
        )
    # Remove the ICOMP bibliography's local spacing directives only at the end.
    main = re.sub(
        r"\\begingroup\s*\\small\s*\\setlength\{\\bibsep\}\{[^}]+\}\s*$", "", main
    )
    body = main.replace(declarations, "").rstrip().removesuffix(r"\clearpage")
    decl = "" if declarations not in main else expand(declarations)
    if not preview and not all(
        r"\section*{" + t + "}" in decl
        for t in ("Impact Statement", "AI Disclosure Statement")
    ):
        raise ValueError("Check both unnumbered declarations.")
    bibliography = re.search(r"\\bibliography\{([^{}]+)\}", raw)
    for name in bibliography[1].split(","):
        shutil.copyfile(PAPER / (name + ".bib"), OUT / (name + ".bib"))
    tex = start.replace("PAPERTITLE", title) + typeset(expand(body))
    tex += (
        "\n\\clearpage\n\\label{review:extras}\n"
        + decl
        + "\n\\bibliographystyle{icml2027}\n"
        + bibliography[0]
    )
    tex = appendix(tex) + "\n\\end{document}\n"
    check_anonymous(tex)
    tex = IMAGES.sub(image, tex)
    for rows in re.findall(r"\\readrows\s+([\w.-]+\.tex)", tex):
        shutil.copyfile(PAPER / rows, OUT / rows)
    return tex


def build(preview, style):
    OUT.mkdir(exist_ok=True, parents=True)
    load_style(style)
    name = "icml-layout" if preview else "icml-review"
    tex = article(preview)
    (OUT / (name + ".tex")).write_text(tex, encoding="utf8")
    latex = [
        "latexmk",
        "-pdf",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-no-shell-escape",
        name + ".tex",
    ]
    with (OUT / (name + "-build.txt")).open("wb") as f:
        subprocess.run(latex, cwd=OUT, stdout=f, stderr=f, check=True)
    pdf = OUT / (name + ".pdf")

    def output(cmd):
        return subprocess.check_output(cmd, cwd=OUT, encoding="utf8", errors="replace")

    text = output(["pdftotext", "-layout", name + ".pdf", "-"])
    pages = text.rstrip("\n\f").split("\f")
    (OUT / (name + ".txt")).write_text(text, encoding="utf8")
    meta = output(["pdfinfo", name + ".pdf"])
    check_anonymous(text + meta)
    if not re.search(r"Author:\s+Anonymous Authors", meta):
        raise ValueError("Check author information and metadata.")
    fonts = output(["pdffonts", name + ".pdf"]).splitlines()[2:]
    if not fonts or not all(
        "Type 1" in line and line.split()[-5] == "yes" for line in fonts
    ):
        raise ValueError("Check font embedding.")
    aux = (OUT / (name + ".aux")).read_text(encoding="utf8")
    count = (
        int(re.search(r"\\newlabel\{review:extras\}\{\{[^}]*\}\{(\d+)\}", aux)[1]) - 1
    )
    print(f"{pdf}: {count} body pages, {len(pages)} total, {pdf.stat().st_size} bytes.")
    if len(pages) <= count or count > 8 or pdf.stat().st_size > 50_000_000:
        raise ValueError("Check size or page count.")
    log = (OUT / (name + ".log")).read_text(errors="replace")
    if re.search(
        r"Overfull|multiply defined|undefined (?:references|citations)|destination with the same identifier|Missing character",
        log,
    ):
        raise ValueError(
            "Check the TeX log for formatting and cross-reference warnings."
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--style", type=Path, default=OUT / "icml2027.zip")
    cli.add_argument(
        "--preview",
        action="store_true",
        help="Layout test before declarations are supplied",
    )
    args = cli.parse_args()
    build(args.preview, args.style)
