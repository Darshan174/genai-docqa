from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from markdown import markdown
from pypdf import PdfReader

from docqa.utils.text import normalize_whitespace


@dataclass
class DocumentSection:
    text: str
    metadata: dict


@dataclass
class LoadedDocument:
    source_path: str
    metadata: dict
    sections: list[DocumentSection]


def load_document(path: str) -> LoadedDocument:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(file_path)
    if suffix in {".md", ".markdown"}:
        return load_markdown(file_path)
    return load_text(file_path)


def load_pdf(path: Path) -> LoadedDocument:
    reader = PdfReader(str(path))
    sections: list[DocumentSection] = []
    for idx, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = normalize_whitespace(text)
        if not text:
            continue
        sections.append(
            DocumentSection(
                text=text,
                metadata={
                    "page": idx + 1,
                    "section_type": "page",
                },
            )
        )
    return LoadedDocument(
        source_path=str(path),
        metadata={"title": path.name, "type": "pdf", "pages": len(reader.pages)},
        sections=sections,
    )


def load_markdown(path: Path) -> LoadedDocument:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    sections: list[DocumentSection] = []

    current_lines: list[str] = []
    current_heading: str | None = None

    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            if current_lines:
                section_text = _render_markdown_section("\n".join(current_lines))
                if section_text:
                    sections.append(
                        DocumentSection(
                            text=section_text,
                            metadata={
                                "section_type": "markdown",
                                "heading": current_heading or path.name,
                            },
                        )
                    )
            current_heading = stripped.lstrip("#").strip() or path.name
            current_lines = [current_heading]
        else:
            current_lines.append(line)

    if current_lines:
        section_text = _render_markdown_section("\n".join(current_lines))
        if section_text:
            sections.append(
                DocumentSection(
                    text=section_text,
                    metadata={
                        "section_type": "markdown",
                        "heading": current_heading or path.name,
                    },
                )
            )

    if not sections:
        text = normalize_whitespace(raw)
        if text:
            sections.append(
                DocumentSection(text=text, metadata={"section_type": "markdown"})
            )

    return LoadedDocument(
        source_path=str(path),
        metadata={"title": path.name, "type": "markdown"},
        sections=sections,
    )


def _render_markdown_section(raw: str) -> str:
    html = markdown(raw)
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text("\n")
    return normalize_whitespace(text)


def load_text(path: Path) -> LoadedDocument:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = normalize_whitespace(raw)
    sections: list[DocumentSection] = []
    if text:
        sections.append(DocumentSection(text=text, metadata={"section_type": "text"}))
    return LoadedDocument(
        source_path=str(path),
        metadata={"title": path.name, "type": "text"},
        sections=sections,
    )
