"""Compile a manuscript-only anonymous review copy of an existing BRACE manuscript."""
import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def make_copy(source, output):
    output.mkdir(parents=True, exist_ok=True)
    identifiers = re.compile(r"Chaturvedi|Thakur|IIT[ -]?Mandi|Technology Mandi|s24124|/wd/users/|/users/home/|/home/s24124|CARE 2026", re.I)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        tmp = Path(scratch)
        inputs = [source / n for n in ("main.tex", "preamble.tex", "references.bib")]
        for folder, pattern in (("sections", "*.tex"), ("generated", "*.tex"), ("figures", "*.pdf")):
            inputs.extend(sorted((source / folder).glob(pattern)))
        for path in inputs:
            dest = tmp / path.relative_to(source)
            dest.parent.mkdir(exist_ok=True)
            if path.suffix == ".pdf":
                shutil.copyfile(path, dest)
                continue
            txt = path.read_text()
            if dest.name == "main.tex":
                txt = txt.replace(r"\newif\ifanonymous", "").replace(r"\anonymousfalse", "")
                txt, n = re.subn(r"(?ms)^\\ifanonymous\s*\\author\{Anonymous authors\}.*?^\\fi\s*$",
                                 lambda _: r"\author{Anonymous authors}", txt)
                if n != 1:
                    raise ValueError("Unexpected author block")
            # Remove full-line authoring comments (some identify the authors' talk).
            txt = "".join(line for line in txt.splitlines(keepends=True) if not line.lstrip().startswith("%"))
            if identifiers.search(txt):
                raise ValueError(f"Identifying text in {dest.name}")
            dest.write_text(txt)
        note = tmp / "PACKAGE.txt"
        note.write_text("Anonymous review copy of the v2 manuscript, with the files required to compile it. "
                        "The separately maintained research supplement, registration records and market-data "
                        "files are outside this manuscript package. Venue formatting and author declarations "
                        "are pending. Compile main.tex with pdfLaTeX, BibTeX and two further pdfLaTeX runs.\n")
        archive = tmp / "source.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for path in inputs:
                rel = path.relative_to(source)
                z.write(tmp / rel, rel.as_posix())
            z.write(note, note.name)
        # Build what a reviewer receives, in a clean directory.
        build = tmp / "build"
        with ZipFile(archive) as z:
            z.extractall(build)
        for cmd in (["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                    ["bibtex", "main"], ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]):
            subprocess.run(cmd, cwd=build, check=True, stdout=subprocess.DEVNULL)
        if re.search(r"undefined references|Citation .* undefined|Reference .* undefined", (build / "main.log").read_text()):
            raise ValueError("Unresolved reference in reviewed manuscript")
        for pdf in [*sorted((build / "figures").glob("*.pdf")), build / "main.pdf"]:
            visible = subprocess.check_output(["pdftotext", str(pdf), "-"]).decode()
            metadata = subprocess.check_output(["pdfinfo", str(pdf)]).decode()
            if identifiers.search(visible + metadata) or (pdf.name == "main.pdf" and "Anonymous authors" not in visible):
                raise ValueError(f"Review identity check failed in {pdf.name}")
        os.replace(archive, output / f"{source.name}_anonymous_source.zip")
        os.replace(build / "main.pdf", output / f"{source.name}_anonymous.pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    make_copy(args.source.resolve(), args.output.resolve())
