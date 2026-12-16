"""Build the files for a double-anonymized submission from paper/main.tex.

Run from anywhere:  python paper/scripts/make_submission.py <out_dir>
Writes into <out_dir>:
  manuscript.tex / .pdf       main.tex without author names, affiliation, e-mail,
                              comment macros and repository link
  highlights-anon.tex / .pdf  highlights.tex with the title only
  title-page.tex / .pdf       title, author, affiliation, corresponding author,
                              competing interest and data availability with the link
  source.zip                  LaTeX sources of the anonymized manuscript

main.tex is only read, never changed. Python standard library only; needs pdflatex and bibtex.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]

AUTHOR_BLOCK = re.compile(r"\\author\[.*?\n\\address\[[^\n]*\n", re.S)
COMMENT_BLOCK = re.compile(r"% Author comment macros.*?\\newcommand\{\\FM\}[^\n]*\n\n", re.S)
REPO_URL = r"\url{https://github.com/mossaiby/CognitiveCore}"
ANON_DATA = (r"The code, the frozen benchmark instances and all result files are openly "
             r"available in a public repository. The link is withheld for the anonymized "
             r"review and is given on the title page.")
DATA_SENTENCE = re.compile(r"The code, the frozen benchmark instances and all result files "
                           r"are openly available at " + re.escape(REPO_URL) + r"\.")
IDENTIFYING = re.compile(r"mossaiby|isfahan|\\author|\\address|\\ead|github", re.I)


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def write(p: Path, text: str) -> None:
    p.write_text(text, encoding="utf-8", newline="\n")


def sub_once(pattern: re.Pattern[str], repl: str, text: str, what: str) -> str:
    new, n = pattern.subn(lambda _m: repl, text)
    if n != 1:
        sys.exit(f"expected one {what}, found {n}")
    return new


def anonymize(main: str) -> str:
    out = sub_once(AUTHOR_BLOCK, "", main, "author block")
    out = sub_once(COMMENT_BLOCK, "", out, "author comment block")
    out = sub_once(DATA_SENTENCE, ANON_DATA, out, "data availability sentence")
    out = out.replace(r"\usepackage[hidelinks,", r"\usepackage[pdfauthor={},hidelinks,", 1)
    hits = sorted({m.group(0) for m in IDENTIFYING.finditer(out)})
    if hits:
        sys.exit(f"identifying text left in manuscript: {hits}")
    return out


def front(main: str) -> tuple[str, str, str]:
    preamble = main[: main.index(r"\begin{document}")]
    title = re.search(r"\\title\{.*?\}\n", main).group(0)
    authors = AUTHOR_BLOCK.search(main).group(0)
    return preamble, title, authors


def section_body(main: str, heading: str) -> str:
    m = re.search(r"\\section\*\{" + re.escape(heading) + r"\}\s*\n\n(.*?)\n", main)
    return m.group(1)


def title_page(main: str) -> str:
    preamble, title, authors = front(main)
    preamble = COMMENT_BLOCK.sub("", preamble)
    competing = section_body(main, "Declaration of competing interest")
    data = section_body(main, "Data availability")
    return (preamble + "\\begin{document}\n\n"
            "\\begingroup\\let\\hrule\\relax   % no rules around the (empty) abstract box\n"
            "\\begin{frontmatter}\n\n" + title + "\n" + authors + "\n\\end{frontmatter}\n\\endgroup\n\n"
            "\\section*{Declaration of competing interest}\n\n" + competing + "\n\n"
            "\\section*{Data availability}\n\n" + data + "\n\n\\end{document}\n")


def anon_highlights(hl: str) -> str:
    out = sub_once(AUTHOR_BLOCK, "", hl, "author block in highlights")
    out = COMMENT_BLOCK.sub("", out)
    out = out.replace("% Title, authors and affiliations: copied verbatim from main.tex",
                      "% Title only: anonymized for review")
    hits = sorted({m.group(0) for m in IDENTIFYING.finditer(out)})
    if hits:
        sys.exit(f"identifying text left in highlights: {hits}")
    return out


def latex(out: Path, name: str, bib: bool = False) -> None:
    run = lambda *cmd: subprocess.run(cmd, cwd=out, stdout=subprocess.DEVNULL, check=False)
    run("pdflatex", "-interaction=nonstopmode", name)
    if bib:
        run("bibtex", name)
        run("pdflatex", "-interaction=nonstopmode", name)
    run("pdflatex", "-interaction=nonstopmode", name)
    log = read(out / f"{name}.log")
    if "undefined" in log.lower() and re.search(r"(Reference|Citation) .* undefined", log):
        sys.exit(f"{name}: undefined references")
    if not (out / f"{name}.pdf").exists():
        sys.exit(f"{name}: no PDF")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    src = read(PAPER / "main.tex")
    write(out / "manuscript.tex", anonymize(src))
    write(out / "title-page.tex", title_page(src))
    write(out / "highlights-anon.tex", anon_highlights(read(PAPER / "highlights.tex")))
    shutil.copy2(PAPER / "main.bib", out / "manuscript.bib")
    manu = read(out / "manuscript.tex").replace(r"\bibliography{main}", r"\bibliography{manuscript}")
    write(out / "manuscript.tex", manu)
    shutil.copytree(PAPER / "tables", out / "tables")
    shutil.copytree(PAPER / "Figures", out / "Figures",
                    ignore=shutil.ignore_patterns("*.aux", "*.log", "*.fls", "*.fdb_latexmk"))

    latex(out, "manuscript", bib=True)
    latex(out, "title-page")
    latex(out, "highlights-anon")

    keep = ["manuscript.tex", "manuscript.bib", "manuscript.bbl"]
    with zipfile.ZipFile(out / "source.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for name in keep:
            zf.write(out / name, name)
        for folder in ("tables", "Figures"):
            for f in sorted((out / folder).rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(out).as_posix())
    print(f"done: {out}")


if __name__ == "__main__":
    main()
