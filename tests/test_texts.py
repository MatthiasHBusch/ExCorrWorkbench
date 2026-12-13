"""Texts users read say what the package does: no desktop shortcut or start menu entry (nothing creates one), the
real row limit of query_measurements, and an installation section in the README."""
import pathlib
import re
import tomllib

import excorr_workbench

PKG = pathlib.Path(excorr_workbench.__file__).resolve().parent
ROOT = PKG.parent.parent


def user_texts():
    for p in sorted((PKG / "web").glob("*.*")) + sorted((PKG / "docs").glob("*.md")) + [ROOT / "README.md"]:
        if p.suffix in (".js", ".html", ".md") and "vendor" not in p.parts:
            yield p, p.read_text(encoding="utf-8")


def test_no_shortcut_or_start_menu_that_nothing_creates():
    for p, text in user_texts():
        for bad in ("desktop shortcut", "start menu"):
            hits = [m.start() for m in re.finditer(bad, text, re.I)]
            assert all("Nothing creates" in text[max(0, i - 40):i + 40] for i in hits), (p.name, bad)


def test_vendored_content_names_its_source_and_licence():
    """The paper's code and the steel test list come from the ExCorr 2.0 repository (CC BY 4.0), plotly.js from its
    authors (MIT). The notices sit inside the package folder, which the wheel takes whole."""
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert meta["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/excorr_workbench"]
    paper = (PKG / "modeling" / "paper" / "NOTICE.txt").read_text(encoding="utf-8")
    web = (PKG / "web" / "vendor" / "NOTICE.txt").read_text(encoding="utf-8")
    assert "github.com/MatthiasHBusch/ExCorr2.0" in paper and "CC BY 4.0" in paper
    assert "creativecommons.org/licenses/by/4.0" in paper
    names = {p.name for p in (PKG / "modeling" / "paper").iterdir() if p.is_file()} - {"__init__.py", "NOTICE.txt",
                                                                                      "fs_steel_papers.SOURCE.txt"}
    assert all(n in paper for n in names), sorted(n for n in names if n not in paper)
    assert "plotly.min.js" in web and "MIT" in web


def test_agent_page_states_the_real_row_limit():
    text = (PKG / "docs" / "agent.md").read_text(encoding="utf-8")
    assert "up to 500 rows per call" not in text and "about 140" in text and "offset" in text


def test_readme_has_an_install_section_that_matches_the_package():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "\n## Install\n" in readme
    install = readme.split("\n## Install\n", 1)[1].split("\n## ", 1)[0]
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert meta["requires-python"] == ">=3.11" and "Python 3.11 or later" in install
    for word in ("pip install", "--download", "--data", "--url", "MatthiasHBusch/ExCorr2.0", "excorr-workbench-mcp"):
        assert word in install, word
