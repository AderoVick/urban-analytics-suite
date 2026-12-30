"""Prepare the Zenodo deposit: metadata in deposit/zenodo.json and the paper bundle zip.

Nothing is uploaded. The author uploads deposit/urban-analytics-suite-paper.zip (or its
contents) from the Zenodo account and pastes the metadata. When Zenodo assigns a
DOI, set "paperDoi" in project.json and rebuild the paper and site.

Run after build_paper.py and build_site.py:

    python experiments/build_deposit.py
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPOSIT = ROOT / "deposit"
ZIP_NAME = "urban-analytics-suite-paper.zip"

# Keep an explicit manifest so the extracted archive can rebuild itself without
# Git and new local files (e.g. credentials, uploads or scratch data) stay out.
BUNDLE = {
    ".": (
        "paper.pdf", "paper.html", "brief.html", "index.html", "planner.css", "planner.js",
        "project.json", "README.md", "LICENSE", "CITATION.cff", "CITATION.bib",
        "requirements.txt", "requirements-dev.txt", "requirements-study.txt", ".gitignore",
    ),
    "app": ("README.md", "main.py"),
    "assets": ("paper.css", "favicon.svg"),
    "data": ("requests.csv", "forecasts.csv"),
    "deposit": ("zenodo.json",),
    "experiments": (
        "__init__.py", "build_deposit.py", "build_paper.py", "build_pdf.py", "build_site.py",
        "make_figures.py", "study.py", "summarize.py",
    ),
    "figures": (
        "fig1_week.png", "fig2_accuracy.png", "fig3_evidence.png", "fig4_capacity.png", "fig5_calibration.png",
    ),
    "paper": ("paper.template.md", "paper.md"),
    "results": (
        "study_forecasts.csv.gz", "key_numbers.json", "weekly_city.csv", "summary_accuracy.csv",
        "summary_bottom_up.csv", "summary_capacity.csv", "summary_coverage_horizon.csv",
        "summary_evidence.csv", "summary_horizon.csv", "summary_intervals.csv",
        "summary_planner_probability.csv", "summary_planner_reliability.csv",
    ),
    "site": ("brief.template.html", "paper.template.html", "research.template.html"),
    "src": ("__init__.py", "arma_model.py", "forecast.py", "generate.py", "preprocess.py"),
    "tests": ("test_dashboard.py", "test_forecast.py", "test_health.py", "test_study.py"),
    "ui": ("Home.py",),
}


def abstract_text(md: str) -> str:
    m = re.search(r"^## Abstract\s*\n+(.+?)\n\n", md, re.S | re.M)
    if not m:
        raise SystemExit("could not find the abstract in paper/paper.md")
    text = m.group(1).strip()
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # links -> link text
    return re.sub(r"[*_]", "", text)


def keywords(md: str) -> list[str]:
    m = re.search(r"^\*\*Keywords\*\*\s*·\s*(.+)$", md, re.M)
    if not m:
        raise SystemExit("could not find the keywords in paper/paper.md")
    return [k.strip() for k in m.group(1).split(",") if k.strip()]


def metadata() -> dict:
    md = (ROOT / "paper" / "paper.md").read_text(encoding="utf-8")
    title = re.search(r'^title:\s*"(.+)"\s*$', md, re.M).group(1)
    date = re.search(r"^date-released:\s*(\d{4}-\d{2}-\d{2})\s*$",
                     (ROOT / "CITATION.cff").read_text(encoding="utf-8"), re.M).group(1)
    version = re.search(r"^version:\s*['\"]?([^'\"\n]+)", (ROOT / "CITATION.cff").read_text(encoding="utf-8"),
                        re.M).group(1).strip()
    base = "https://aderovick.github.io/urban-analytics-suite/"
    return {
        "metadata": {
            "title": title,
            "publication_date": date,
            "resource_type": {"id": "publication-preprint"},
            "creators": [{
                "person_or_org": {
                    "type": "personal",
                    "given_name": "Victor Odhiambo",
                    "family_name": "Adero",
                    "identifiers": [{"scheme": "orcid", "identifier": "0009-0004-9707-9954"}],
                },
            }],
            "description": abstract_text(md),
            "rights": [{"id": "cc-by-4.0"}],
            "languages": [{"id": "eng"}],
            "subjects": [{"subject": k} for k in keywords(md)],
            "version": version,
            "related_identifiers": [
                {"identifier": "https://github.com/AderoVick/urban-analytics-suite", "scheme": "url",
                 "relation_type": {"id": "issupplementedby"}, "resource_type": {"id": "software"}},
                {"identifier": base + "paper.html", "scheme": "url",
                 "relation_type": {"id": "isidenticalto"}, "resource_type": {"id": "publication-preprint"}},
            ],
            "notes": ("Includes the paper (PDF and HTML), a two-page brief, the source of the paper, "
                      "the planner, the experiment code, the saved results and the synthetic data. Code: MIT licence. "
                      "Paper, figures, data and results: CC BY 4.0."),
        },
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
    }


def bundle_files() -> list[Path]:
    out: list[Path] = []
    for folder, names in BUNDLE.items():
        for name in names:
            path = ROOT / folder / name
            if not path.is_file() or path.resolve() != path:
                raise SystemExit(f"missing or redirected bundle file: {path.relative_to(ROOT)}")
            out.append(path)
    return out


def main() -> None:
    DEPOSIT.mkdir(exist_ok=True)
    meta = DEPOSIT / "zenodo.json"
    content = json.dumps(metadata(), indent=2, ensure_ascii=False) + "\n"
    if not meta.exists() or meta.read_text(encoding="utf-8") != content:
        meta.write_text(content, encoding="utf-8", newline="\n")
    files = bundle_files()
    target = DEPOSIT / ZIP_NAME
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, "urban-analytics-suite-paper/" + path.relative_to(ROOT).as_posix())
    size = target.stat().st_size / 1e6
    print(f"deposit/zenodo.json ready; {target.name}: {len(files)} files, {size:.1f} MB")


if __name__ == "__main__":
    main()
