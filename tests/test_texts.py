"""Texts users read say what the package does: no desktop shortcut or start menu entry outside the README's part on
the Windows installer (the package itself creates none), the real row limit of query_measurements, and an
installation section in the README that matches the package and the installer."""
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


def windows_installer_part(text: str) -> tuple[int, int]:
    """Start and end of the README's part on the Windows installer (which does create the start menu entry)."""
    i = text.find("\n### Windows installer")
    return (i, text.find("\n#", i + 1)) if i >= 0 else (-1, -1)


def test_no_shortcut_or_start_menu_that_nothing_creates():
    for p, text in user_texts():
        start, end = windows_installer_part(text)
        for bad in ("desktop shortcut", "start menu"):
            hits = [m.start() for m in re.finditer(bad, text, re.I) if not start <= m.start() < end]
            assert all("nothing creates" in text[max(0, i - 40):i + 40].lower() for i in hits), (p.name, bad)


def test_the_installer_part_matches_the_installer():
    """What the README says about the Windows installer is what installer/excorr_workbench.iss does."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start, end = windows_installer_part(readme)
    part = readme[start:end]
    iss = (ROOT / "installer" / "excorr_workbench.iss").read_text(encoding="utf-8")
    assert start >= 0 and readme.find("\n## Install\n") < start < readme.find("\n### With pip\n")
    assert r"DefaultDirName={localappdata}\Programs\{#AppName}" in iss and '#define AppName "ExCorr Workbench"' in iss
    assert r"%LOCALAPPDATA%\Programs\ExCorr Workbench" in part and "SmartScreen" in part
    assert "PrivilegesRequired=lowest" in iss and "administrator" in part
    for folder in (r"%LOCALAPPDATA%\ExCorrWorkbench\data", r"%LOCALAPPDATA%\ExCorrWorkbench\cache",
                   r"%APPDATA%\ExCorrWorkbench", "THIRD_PARTY_LICENSES.txt", "installer/build_installer.py"):
        assert folder in part, folder
    assert '#define DataFolder "ExCorrWorkbench"' in iss and "MB_DEFBUTTON2" in iss    # asked, kept by default
    from excorr_workbench import config, launcher
    assert config.APP == "ExCorrWorkbench" and f'#define AppMutexName "{launcher.MUTEX}"' in iss
    assert f'#define AppUserModel "{launcher.APP_ID}"' in iss and "-I -m excorr_workbench.launcher" in iss
    # the MCP server of an installation is detected too; the installer knows its folders by the same marker
    assert f'#define McpMutexName "{launcher.MCP_MUTEX}"' in iss and "AppMutex={#AppMutexName},{#McpMutexName}" in iss
    build = (ROOT / "installer" / "build_installer.py").read_text(encoding="utf-8")
    assert f'#define Marker "{launcher.MARKER}"' in iss and f'MARKER = "{launcher.MARKER}"' in build
    app_id = iss.split('#define AppIdPlain "', 1)[1].split('"', 1)[0]
    assert f'APP_ID = "{app_id}"' in build and "OwnRuntime(ExpandConstant('{app}'))" in iss and "ReparsePoint" in iss
    assert "[UninstallDelete]" not in iss                   # the runtime goes only where the marker is ([Code])
    assert "EXCORR_WORKBENCH_*" in part and "pip installation" in part and "excorr_workbench.mcp_server" in part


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
