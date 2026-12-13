"""The documentation pages shipped with the package (docs/*.md). The agent reads them through the MCP server."""
import pathlib

DOCS = pathlib.Path(__file__).resolve().parent / "docs"
# reading order; pages not listed here follow alphabetically
ORDER = ["overview", "data", "limits", "workflows", "agent"]


def _files() -> dict[str, pathlib.Path]:
    found = {p.stem: p for p in DOCS.glob("*.md")}
    return {t: found[t] for t in ORDER if t in found} | {t: found[t] for t in sorted(found) if t not in ORDER}


def page(topic: str) -> str:
    """The Markdown text of a page; KeyError names the pages there are."""
    files = _files()
    key = (topic or "").strip().lower().removesuffix(".md")
    if key not in files:
        raise KeyError(f"There is no page {topic!r}. Pages: {', '.join(files)}.")
    return files[key].read_text(encoding="utf-8")


def topics() -> list[dict]:
    """Every page with its title, its first paragraph and its length."""
    out = []
    for topic, path in _files().items():
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        title = next((x[2:].strip() for x in lines if x.startswith("# ")), topic)
        paras = [p.strip() for p in text.split("\n\n") if p.strip() and not p.lstrip().startswith("#")]
        summary = " ".join(paras[0].split()) if paras else ""
        out.append({"topic": topic, "title": title, "summary": summary[:300], "chars": len(text)})
    return out
