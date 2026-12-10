"""Parse selected paper PDFs and write Docling exports."""

import json
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import ConversionError, DocumentConverter, PdfFormatOption

if TYPE_CHECKING:
    from nodes.paper_search_node import Paper


def pdf_sources(paper: "Paper") -> list[str]:
    doi = (paper["doi"] or "").removeprefix("https://doi.org/")
    acl_id = re.fullmatch(r"10\.18653/v1/([a-zA-Z0-9._-]+)", doi)
    urls = []
    if acl_id:
        urls.append(f"https://aclanthology.org/{acl_id[1]}.pdf")
    pdf_url = paper["pdf_url"]
    if pdf_url and urlsplit(pdf_url).scheme in ("https", "http") and pdf_url not in urls:
        urls.append(pdf_url)
    return urls


def parse_paper_pdfs(papers: list["Paper"], output_dir: Path, *, run_label: str = "run") -> Path:
    """Save Markdown and structured JSON for each available full text."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[\W_]+", "-", run_label.lower()).strip("-")[:48].rstrip("-")
    run_dir = Path(tempfile.mkdtemp(prefix=f"{slug or 'run'}-", dir=output_dir))
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    entries = []

    for rank, paper in enumerate(papers, 1):
        entry = {"rank": rank, "id": paper["id"], "title": paper["title"]}
        entries.append(entry)
        sources = pdf_sources(paper)
        errors = []
        for url in sources:
            try:
                result = converter.convert(url)
            except (ConversionError, OSError, ValueError) as exc:
                errors.append({"url": url, "error": str(exc)})
                continue

            document = result.document
            paper_id = paper["id"].rsplit("/", 1)[-1]
            stem = f"{rank:02d}-{paper_id}"
            markdown_path = run_dir / f"{stem}.md"
            json_path = run_dir / f"{stem}.json"
            markdown_path.write_text(document.export_to_markdown(), encoding="utf-8")
            document.save_as_json(json_path)
            entry.update(
                status="parsed", pdf_url=url, markdown=markdown_path.name, json=json_path.name,
                pages=len(document.pages), tables=len(document.tables),
            )
            break
        else:
            entry.update(status="failed" if sources else "missing_pdf", errors=errors)

    manifest = run_dir / "manifest.json"
    manifest.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
