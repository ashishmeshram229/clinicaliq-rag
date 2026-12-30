from __future__ import annotations
import uuid
from pathlib import Path
from ..types import SourceDocument


def load_documents(paths: list[str]) -> list[SourceDocument]:
    docs = []
    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        mime = _mime(path)
        try:
            text = _extract(path, mime)
        except Exception:
            continue
        if not text.strip():
            continue
        docs.append(
            SourceDocument(
                id=str(uuid.uuid4()),
                title=path.stem,
                path=str(path),
                mime_type=mime,
                text=text,
            )
        )
    return docs


def _mime(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".pdf": "application/pdf",
        ".md": "text/markdown",
        ".txt": "text/plain",
    }.get(ext, "text/plain")


def _extract(path: Path, mime: str) -> str:
    if mime == "application/pdf":
        return _extract_pdf(path)
    if mime == "text/markdown":
        return _extract_markdown(path)
    return path.read_text(encoding="utf-8", errors="replace")


def _extract_pdf(path: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def _extract_markdown(path: Path) -> str:
    import frontmatter
    post = frontmatter.load(str(path))
    return post.content
