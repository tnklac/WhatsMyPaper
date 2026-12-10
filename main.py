"""CLI and HTTP API for the paper search workflow."""

import argparse
import json
from pathlib import Path
from urllib.error import URLError

from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from nodes.paper_search_node import TOPIC_QUERIES, PaperSearchInput, Venue, paper_search_node
from tools.search_openalex import SearchArgumentError, VenueLookupError, openalex_error_message


app = FastAPI(title="Paper Search")


@app.get("/papers/topics")
def list_topics() -> dict[str, list[str]]:
    return {field: list(topics) for field, topics in TOPIC_QUERIES.items()}


@app.post("/papers/search")
def search(request: PaperSearchInput) -> dict:
    try:
        return paper_search_node(request)
    except (SearchArgumentError, VenueLookupError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (URLError, TimeoutError) as exc:
        raise HTTPException(status_code=502, detail=openalex_error_message(exc)) from exc


def main():
    parser = argparse.ArgumentParser(description="Search OpenAlex with explicit paper filters.")
    parser.add_argument("query", nargs="?", help="Topic keywords.")
    parser.add_argument("--field", choices=TOPIC_QUERIES, help="Research field.")
    parser.add_argument("--topic", help="Task or method to search within the selected field.")
    venue_filter = parser.add_mutually_exclusive_group()
    venue_filter.add_argument("--conference", help="Conference name or acronym.")
    venue_filter.add_argument("--journal", help="Full journal name or OpenAlex source ID.")
    parser.add_argument("--start-year", type=int, help="First publication year to include.")
    parser.add_argument("--end-year", type=int, help="Last publication year to include.")
    parser.add_argument("--top-k", type=int, default=10, help="Maximum number of papers to return (default: 10).")
    parser.add_argument("--parse-pdfs", action="store_true", help="Save Docling outputs for the selected papers.")
    parser.add_argument("--analyze-manifest", type=Path, help="Analyze the papers in an existing Docling manifest.")
    parser.add_argument("--output-dir", type=Path, default=Path("parsed_papers"), help="Directory for Docling outputs.")
    args = parser.parse_args()

    if args.analyze_manifest is not None:
        from nodes.analysis_node import GeminiUnavailableError, analyze_manifest

        try:
            outputs = analyze_manifest(args.analyze_manifest)
        except GeminiUnavailableError as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps({"analyses": [str(path) for path in outputs]}, indent=2))
        return

    try:
        venue = None
        if args.conference is not None:
            venue = Venue(type="conference", name=args.conference)
        elif args.journal is not None:
            venue = Venue(type="journal", name=args.journal)
        request = PaperSearchInput(
            query=args.query, field=args.field, topic=args.topic, venue=venue, start_year=args.start_year,
            end_year=args.end_year, top_k=args.top_k,
        )
        result = paper_search_node(request)
    except (ValidationError, SearchArgumentError, VenueLookupError) as exc:
        parser.error(str(exc))
    except (URLError, TimeoutError) as exc:
        parser.exit(1, openalex_error_message(exc) + "\n")
    if args.parse_pdfs:
        from nodes.pdf_parse_node import parse_paper_pdfs

        run_label = request.query or (venue.name if venue else "run")
        if request.field is not None and request.topic is not None:
            run_label = f"{request.field}-{request.topic}"
        manifest = parse_paper_pdfs(result["papers"], args.output_dir, run_label=run_label)
        result = {**result, "pdf_parse_manifest": str(manifest)}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
