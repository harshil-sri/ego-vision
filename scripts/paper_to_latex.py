"""Convert paper/draft.md to LaTeX (paper/latex/paper.tex) and build the PDF.

The Markdown draft stays the single source of the text. This script handles
only what the draft uses: headings, paragraphs, bold, italic, inline code,
bullet and numbered lists, pipe tables (with an italic note after them),
figures with an italic caption after them, and citations.

Citations: paper/cites.json maps a literal text in the draft (for example
"ProAssist (arXiv 2506.05904)") to [replacement text, bibtex key]. The text
is replaced by the replacement plus \\citep{key}. Entries are in
paper/references.bib.

Usage:  python -m scripts.paper_to_latex            # writes paper/latex/paper.tex and builds paper.pdf
        python -m scripts.paper_to_latex --no-pdf
        python -m scripts.paper_to_latex --journal ijhcs   # also paper/latex/ijhcs.tex (Elsevier elsarticle)
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

SRC = Path("paper/draft.md")
OUT = Path("paper/latex")

PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[a4paper,margin=25mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{textcomp}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{caption}
\usepackage[round,authoryear]{natbib}
\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{2192}{\ensuremath{\rightarrow}}
\DeclareUnicodeCharacter{2190}{\ensuremath{\leftarrow}}
\DeclareUnicodeCharacter{00B2}{\textsuperscript{2}}
\setlength{\parskip}{0.4em}
\setlength{\parindent}{0pt}
\captionsetup{font=small,labelfont=bf}
"""

NARROW = {"fig3_proassist", "fig4_across_datasets"}  # one-column figures, drawn 3.4 in wide
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def esc(t: str) -> str:
    return "".join(SPECIAL.get(c, c) for c in t)


def inline(t: str, cites: dict) -> str:
    """Escape a line of Markdown text and turn its inline markup into LaTeX."""
    tokens: list[str] = []

    def keep(s: str) -> str:
        tokens.append(s)
        return f"\x00{len(tokens) - 1}\x00"

    for lit, rep in sorted(cites.items(), key=lambda kv: -len(kv[0])):
        if lit in t:  # "@[key1,key2]" in the replacement becomes a \citep
            t = t.replace(lit, re.sub(r"@(t?)\[([^\]]+)\]", lambda m: keep(
                ("\\citet{" if m.group(1) else "~\\citep{") + m.group(2) + "}"), rep))
    t = re.sub(r"`([^`]+)`", lambda m: keep(r"\texttt{" + esc(m.group(1)).replace("/", r"/\allowbreak{}") + "}"), t)
    t = re.sub(r"(https?://[^\s)]+?)([.,;]?)(?=\s|\)|$)", lambda m: keep(r"\url{" + m.group(1) + "}") + m.group(2), t)
    t = t.replace("\\*", keep("*"))
    t = esc(t)
    t = re.sub(r"(^|[\s(\[])-(?=\d)", r"\1\\textminus{}", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
    t = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", t)
    t = re.sub(r"(?<=\d) to (?=[-+]?\d)", " to ", t)
    t = t.replace('"', "''").replace("''", "''")
    t = re.sub(r"(^|[\s(\[])''", r"\1``", t)
    return re.sub(r"\x00(\d+)\x00", lambda m: tokens[int(m.group(1))], t)


def table(rows: list[str], note: str, cites: dict) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[2:]
    n = len(head)
    spec = "l" + "Y" * (n - 1) if n > 2 else "lY"
    out = [r"\begin{table}[ht]", r"\centering\small", rf"\begin{{tabularx}}{{\linewidth}}{{{spec}}}", r"\toprule",
           " & ".join(inline(c, cites) for c in head) + r" \\", r"\midrule"]
    out += [" & ".join(inline(c, cites) for c in (r + [""] * n)[:n]) + r" \\" for r in body]
    out += [r"\bottomrule", r"\end{tabularx}"]
    if note:
        out.append(r"\par\smallskip\parbox{\linewidth}{\footnotesize " + inline(note, cites) + "}")
    out.append(r"\end{table}")
    return "\n".join(out)


def figure(path: str, caption: str, cites: dict) -> str:
    pdf = Path(path).with_suffix(".pdf").name
    cap = re.sub(r"^Figure \d+\.\s*", "", caption.strip().strip("*"))
    label = Path(path).stem
    width = r"0.62\linewidth" if label in NARROW else r"\linewidth"
    return "\n".join([r"\begin{figure}[ht]", r"\centering", rf"\includegraphics[width={width}]{{figures/{pdf}}}",
                      rf"\caption{{{inline(cap, cites)}}}", rf"\label{{fig:{label}}}", r"\end{figure}"])


def convert(md: str, cites: dict) -> str:
    lines = md.splitlines()
    title = lines[0].lstrip("# ").strip()
    body: list[str] = []
    i = 1
    in_abstract = False
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("Draft ") and i < 6:  # the status paragraph of the draft is not part of the paper
            while i < len(lines) and lines[i].strip():
                i += 1
            continue
        if ln.startswith("## "):
            if in_abstract:
                body.append(r"\end{abstract}")
                in_abstract = False
            h = ln[3:].strip()
            if h == "Abstract":
                body.append(r"\begin{abstract}")
                in_abstract = True
            elif re.match(r"\d+\. ", h):
                body.append(r"\section{" + inline(re.sub(r"^\d+\.\s*", "", h), cites) + "}")
            else:
                body.append(r"\section*{" + inline(h, cites) + "}")
            i += 1
            continue
        if ln.startswith("### "):
            body.append(r"\subsection{" + inline(re.sub(r"^\d+\.\d+\s*", "", ln[4:].strip()), cites) + "}")
            i += 1
            continue
        m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", ln)
        if m:
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            cap = []
            while j < len(lines) and lines[j].strip():
                cap.append(lines[j].strip())
                j += 1
            body.append(figure(m.group(1), " ".join(cap), cites))
            i = j
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            note = ""
            if j < len(lines) and lines[j].startswith("*") and not lines[j].startswith("**"):
                k, nl = j, []
                while k < len(lines) and lines[k].strip():
                    nl.append(lines[k].strip())
                    k += 1
                note, i = " ".join(nl).strip("*"), k
            body.append(table(rows, note, cites))
            continue
        if re.match(r"^(- |\d+\. )", ln):
            env = "itemize" if ln.startswith("- ") else "enumerate"
            items: list[str] = []
            while i < len(lines) and (re.match(r"^(- |\d+\. )", lines[i]) or (lines[i].startswith("  ") and items)):
                if re.match(r"^(- |\d+\. )", lines[i]):
                    items.append(re.sub(r"^(- |\d+\. )", "", lines[i]).strip())
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            body.append(rf"\begin{{{env}}}" + "".join("\n\\item " + inline(it, cites) for it in items) + f"\n\\end{{{env}}}")
            continue
        if not ln.strip():
            body.append("")
            i += 1
            continue
        para = []
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|- |\d+\. )", lines[i]):
            para.append(lines[i].strip())
            i += 1
        body.append(inline(" ".join(para), cites))
    if in_abstract:
        body.append(r"\end{abstract}")
    head = [PREAMBLE, r"\title{" + inline(title, cites) + "}",
            r"\author{Harshil Srivastav\\[2pt]"
            r"\small Artificial Intelligence and Machine Learning, School of Engineering \& Technology,\\"
            r"\small Vivekananda Institute of Professional Studies -- Technical Campus,\\"
            r"\small AU-Block, Outer Ring Road, Pitampura, Delhi 110034, India\\"
            r"\small \texttt{thisisharshil@gmail.com}}",
            r"\date{" + "December 2026" + "}", r"\begin{document}", r"\maketitle"]
    tail = [r"\bibliographystyle{plainnat}", r"\bibliography{references}", r"\end{document}"]
    return "\n".join(head + body + tail) + "\n"


IJHCS = Path("paper/ijhcs")
KEYWORDS = ["Proactive assistants", "Egocentric video", "Interruption timing", "Hand actions",
            "Wearable assistants", "Pre-registration"]
ELS_PREAMBLE = r"""\documentclass[preprint,12pt,authoryear]{elsarticle}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{textcomp}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{caption}
\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{2192}{\ensuremath{\rightarrow}}
\DeclareUnicodeCharacter{2190}{\ensuremath{\leftarrow}}
\DeclareUnicodeCharacter{00B2}{\textsuperscript{2}}
\captionsetup{font=small,labelfont=bf}
\journal{International Journal of Human-Computer Studies}
"""


def journal_tex(md: str, cites: dict) -> str:
    """The IJHCS version: elsarticle, front matter with keywords, and the journal's statements."""
    md = md[:md.index("\n## Statements")] + "\n\n" + (IJHCS / "statements.md").read_text(encoding="utf-8")
    tex = convert(md, cites)
    title = re.search(r"\\title\{(.*)\}\n", tex).group(1)
    body = tex.split("\\maketitle", 1)[1].rsplit("\\bibliographystyle", 1)[0]
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S)
    body = body[:m.start()] + body[m.end():]
    front = [ELS_PREAMBLE, r"\begin{document}", r"\begin{frontmatter}", rf"\title{{{title}}}",
             r"\author{Harshil Srivastav\corref{cor1}}", r"\ead{thisisharshil@gmail.com}",
             r"\cortext[cor1]{Corresponding author.}",
             r"\affiliation{organization={Artificial Intelligence and Machine Learning, School of Engineering \& "
             r"Technology, Vivekananda Institute of Professional Studies -- Technical Campus},"
             r" addressline={AU-Block, Outer Ring Road, Pitampura}, city={Delhi}, postcode={110034}, country={India}}",
             r"\begin{abstract}" + m.group(1) + r"\end{abstract}",
             r"\begin{keyword}" + " \\sep ".join(KEYWORDS) + r"\end{keyword}", r"\end{frontmatter}"]
    return "\n".join(front) + body + "\\bibliographystyle{elsarticle-harv}\n\\bibliography{references}\n\\end{document}\n"


def check_ijhcs(md: str) -> None:
    """Print the IJHCS limits that the files must meet."""
    ab = md[md.index("## Abstract"):md.index("## 1. ")]
    n = len(re.findall(r"\S+", ab)) - 2
    print(f"abstract: {n} words (limit 250)" + ("  WARNING" if n > 250 else ""))
    hl = [ln[2:].strip() for ln in (IJHCS / "highlights.md").read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]
    bad = [h for h in hl if len(h) > 85]
    print(f"highlights: {len(hl)} (3 to 5), longest {max(map(len, hl))} characters (limit 85)"
          + ("  WARNING" if bad or not 3 <= len(hl) <= 5 else ""))
    print(f"keywords: {len(KEYWORDS)} (limit 7)")


def build(name: str) -> None:
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
                       cwd=OUT, capture_output=True, text=True, errors="replace")
    print(r.stdout[-1500:] if r.returncode else f"built {OUT / (name + '.pdf')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--journal", choices=["ijhcs"], help="also write the journal version")
    a = ap.parse_args()
    cites_path = Path("paper/cites.json")
    cites = json.loads(cites_path.read_text(encoding="utf-8")) if cites_path.exists() else {}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    for f in Path("paper/figures").glob("*.pdf"):
        shutil.copy(f, OUT / "figures" / f.name)
    if Path("paper/references.bib").exists():
        shutil.copy("paper/references.bib", OUT / "references.bib")
    md = SRC.read_text(encoding="utf-8")
    flat = re.sub(r"\s+", " ", md)
    for lit in cites:  # an edited sentence would otherwise lose its citation without a sign
        if lit not in flat:
            print(f"WARNING: citation text not found in the draft: {lit!r}")
    tex = convert(md, cites)
    (OUT / "paper.tex").write_text(tex, encoding="utf-8")
    print(f"wrote {OUT / 'paper.tex'} ({len(cites)} citation patterns)")
    if not a.no_pdf:
        build("paper")
    if a.journal == "ijhcs":
        check_ijhcs(md)
        (OUT / "ijhcs.tex").write_text(journal_tex(md, cites), encoding="utf-8")
        print(f"wrote {OUT / 'ijhcs.tex'}")
        if not a.no_pdf:
            build("ijhcs")


if __name__ == "__main__":
    main()
