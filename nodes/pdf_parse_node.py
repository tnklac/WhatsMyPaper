"""Parse selected paper PDFs and write Docling exports."""

import json
import os
import re
import ssl
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.error import URLError
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import ConversionError, DocumentConverter, PdfFormatOption

from tools.search_openalex import get_openalex_json, openalex_error_message

if TYPE_CHECKING:
    from nodes.paper_search_node import Paper


def doi_pdf_sources(doi: str, errors: list[dict[str, str]]) -> Iterator[str]:
    """Look up PDF links for an exact DOI when the initial sources do not work."""
    openalex_work = f"works/https://doi.org/{quote(doi)}"
    try:
        work = get_openalex_json(openalex_work, select="locations")
    except (URLError, TimeoutError, ValueError) as exc:
        message = openalex_error_message(exc) if isinstance(exc, (URLError, TimeoutError)) else str(exc)
        errors.append({"url": f"https://api.openalex.org/{openalex_work}", "error": message})
    else:
        for location in work.get("locations") or []:
            if pdf_url := location.get("pdf_url"):
                yield pdf_url

    crossref_url = f"https://api.crossref.org/works/{quote(doi)}"
    try:
        context = ssl.create_default_context()
        system_ca = Path("/etc/ssl/certs/ca-certificates.crt")
        if not os.getenv("SSL_CERT_FILE") and system_ca.is_file():
            context.load_verify_locations(cafile=str(system_ca))
        with urlopen(crossref_url, timeout=15, context=context) as response:
            links = json.load(response)["message"].get("link") or []
    except (OSError, ValueError) as exc:
        errors.append({"url": crossref_url, "error": str(exc)})
        return
    for link in links:
        url = link.get("URL")
        if not url:
            continue
        path = urlsplit(url).path.casefold()
        if link.get("content-type") == "application/pdf" or path.endswith(".pdf") or "/pdf/" in path:
            yield url


def pdf_sources(paper: "Paper", errors: list[dict[str, str]]) -> Iterator[str]:
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", (paper["doi"] or "").strip(), flags=re.I)
    acl_id = re.fullmatch(r"10\.18653/v1/([a-zA-Z0-9._-]+)", doi)
    if acl_id:
        yield f"https://aclanthology.org/{acl_id[1]}.pdf"
    if pdf_url := paper["pdf_url"]:
        yield pdf_url
    if re.fullmatch(r"10\.\d{4,9}/\S+", doi):
        yield from doi_pdf_sources(doi, errors)


def pdf_converter() -> DocumentConverter:
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


def export_document(document, output_dir: Path, entry: dict) -> None:
    paper_id = entry["id"].rsplit("/", 1)[-1]
    stem = f"{entry['rank']:02d}-{paper_id}"
    markdown, structured = f"{stem}.md", f"{stem}.json"
    (output_dir / markdown).write_text(document.export_to_markdown(), encoding="utf-8")
    document.save_as_json(output_dir / structured)
    entry.update(status="parsed", markdown=markdown, json=structured, pages=len(document.pages), tables=len(document.tables))


def upload_paper_pdf(manifest: Path, paper_id: str, pdf: bytes) -> dict:
    """Parse an uploaded PDF and publish it for one unresolved manifest entry."""
    from fcntl import LOCK_EX, flock

    def read_target():
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        entry = next((item for item in entries if item["id"].rsplit("/", 1)[-1] == paper_id), None)
        if entry is None:
            raise LookupError("Paper not found in this run.")
        if entry["status"] == "parsed":
            raise FileExistsError("This paper already has a parsed PDF.")
        return entries, entry

    read_target()
    if not pdf.startswith(b"%PDF-"):
        raise ValueError("The uploaded file must be a PDF.")
    with tempfile.TemporaryDirectory(dir=manifest.parent) as directory:
        staging = Path(directory)
        source = staging / "upload.pdf"
        source.write_bytes(pdf)
        try:
            document = pdf_converter().convert(source).document
        except (ConversionError, ValueError) as exc:
            raise ValueError("Docling could not read the uploaded PDF.") from exc
        if not document.pages:
            raise ValueError("The uploaded PDF has no readable pages.")

        with (manifest.parent / ".manifest.lock").open("a") as lock:
            flock(lock, LOCK_EX)
            entries, entry = read_target()
            export_document(document, staging, entry)
            entry.update(pdf_source="upload", pdf_url=None)
            staged_manifest = staging / manifest.name
            staged_manifest.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            for key in ("markdown", "json"):
                (staging / entry[key]).replace(manifest.parent / entry[key])
            staged_manifest.replace(manifest)
    return entry


def parse_paper_pdfs(papers: list["Paper"], output_dir: Path, *, run_label: str = "run") -> Path:
    """Save Markdown and structured JSON for each available full text."""
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[\W_]+", "-", run_label.lower()).strip("-")[:48].rstrip("-")
    run_dir = Path(tempfile.mkdtemp(prefix=f"{slug or 'run'}-", dir=output_dir))
    converter = pdf_converter()
    entries = []

    for rank, paper in enumerate(papers, 1):
        landing_page_url = paper.get("landing_page_url") or paper["doi"] or paper["id"]
        entry = {
            "rank": rank, "id": paper["id"], "title": paper["title"],
            "landing_page_url": landing_page_url if urlsplit(landing_page_url).scheme in ("http", "https") else paper["id"],
        }
        entries.append(entry)
        errors = []
        tried = {}
        for url in pdf_sources(paper, errors):
            if url in tried or urlsplit(url).scheme not in ("https", "http"):
                continue
            tried[url] = None
            try:
                result = converter.convert(url)
            except (ConversionError, OSError, ValueError) as exc:
                errors.append({"url": url, "error": str(exc)})
                continue

            export_document(result.document, run_dir, entry)
            entry["pdf_url"] = url
            if errors:
                entry["errors"] = errors
            break
        else:
            entry.update(status="failed" if tried else "missing_pdf", errors=errors)
        entry["pdf_links"] = list(tried)

    manifest = run_dir / "manifest.json"
    manifest.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
