"""CLI and HTTP API for the paper search workflow."""

import argparse
import json
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, HTTPException
from pydantic import ValidationError

from nodes.paper_search_node import TOPIC_QUERIES, PaperSearchInput, Venue, paper_search_node
from tools.search_openalex import SearchArgumentError, VenueLookupError, openalex_error_message


app = FastAPI(title="Paper Search")
PDF_RUNS_DIR = Path("parsed_papers")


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


def run_manifest(run_id: str) -> Path:
    root = PDF_RUNS_DIR.resolve()
    run = (root / run_id).resolve()
    manifest = run / "manifest.json"
    if run.parent != root or run.name != run_id or manifest.is_symlink() or not manifest.is_file():
        raise HTTPException(status_code=404, detail="PDF parsing run not found.")
    return manifest


@app.get("/papers/runs/{run_id}")
def get_paper_run(run_id: str) -> dict:
    entries = json.loads(run_manifest(run_id).read_text(encoding="utf-8"))
    for entry in entries:
        if "pdf_links" not in entry:
            urls = [entry.get("pdf_url"), *(error.get("url") for error in entry.get("errors", []))]
            entry["pdf_links"] = list(dict.fromkeys(
                url for url in urls if url and urlsplit(url).scheme in ("http", "https")
                and urlsplit(url).hostname not in ("api.openalex.org", "api.crossref.org")
            ))
        entry.setdefault("landing_page_url", entry["id"])
    return {"run_id": run_id, "papers": entries}


@app.post("/papers/runs/{run_id}/{paper_id}/pdf")
def upload_pdf(run_id: str, paper_id: str, pdf: bytes = Body(media_type="application/pdf")) -> dict:
    manifest = run_manifest(run_id)
    from nodes.pdf_parse_node import upload_paper_pdf

    try:
        return upload_paper_pdf(manifest, paper_id, pdf)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def main():
    parser = argparse.ArgumentParser(description="Search OpenAlex with explicit paper filters.")
    parser.add_argument("query", nargs="?", help="Topic keywords.")
    parser.add_argument("--field", choices=TOPIC_QUERIES, help="Research field.")
    parser.add_argument("--topic", help="Task or method to search within the selected field.")
    venue_filter = parser.add_mutually_exclusive_group()
    venue_filter.add_argument("--conference", help="Conference name or acronym.")
    venue_filter.add_argument("--journal", help="Full journal name or OpenAlex source ID.")
    parser.add_argument(
        "--start-year", type=int,
        help="First publication year to include (defaults to the last 5 years when no year bound is given).",
    )
    parser.add_argument("--end-year", type=int, help="Last publication year to include.")
    parser.add_argument("--top-k", type=int, default=10, help="Maximum number of papers to return (default: 10).")
    parser.add_argument("--parse-pdfs", action="store_true", help="Save Docling outputs for the selected papers.")
    analysis_mode = parser.add_mutually_exclusive_group()
    analysis_mode.add_argument("--analyze-manifest", type=Path, help="Analyze the papers in an existing Docling manifest.")
    analysis_mode.add_argument(
        "--plan-analysis", type=Path, nargs="+", metavar="REPORT",
        help="Shortlist experiments from saved analysis reports with contribution links.",
    )
    analysis_mode.add_argument(
        "--probe", type=Path, metavar="SCRIPT",
        help="Run or export a workload probe script.",
    )
    analysis_mode.add_argument(
        "--probe-batch", type=Path, nargs="+", metavar="SCRIPT",
        help="Run or export multiple workload probe scripts in a single batch.",
    )
    analysis_mode.add_argument(
        "--import-probe", type=Path, metavar="PROBE_JSON",
        help="Merge a saved workload probe JSON into an analysis report (requires --into).",
    )
    analysis_mode.add_argument(
        "--generate-probe", type=Path, metavar="REPORT_JSON",
        help="Generate a workload probe script from a saved analysis report.",
    )
    analysis_mode.add_argument(
        "--list-experiments", type=Path, metavar="REPORT_JSON",
        help="List candidate experiments from a saved analysis report.",
    )
    analysis_mode.add_argument(
        "--build-experiments", type=Path, metavar="REPORT_JSON",
        help="Build (and optionally run) a subset of experiments from a saved analysis report.",
    )
    parser.add_argument(
        "--probe-backend", choices=("kaggle", "local", "export_only"), default="export_only",
        help="Workload probe backend (default: export_only).",
    )
    parser.add_argument("--kaggle-user", help="Kaggle username for the kaggle probe backend.")
    parser.add_argument("--kaggle-slug", help="Kaggle kernel slug (or user/slug) for the kaggle probe backend.")
    parser.add_argument("--kaggle-token", help="Optional Kaggle API token (prefer KAGGLE_API_TOKEN or KAGGLE_API_KEY env).")
    parser.add_argument(
        "--probe-out", type=Path, default=Path("probe_output"), metavar="DIR",
        help="Output directory for workload probe artifacts (default: probe_output).",
    )
    parser.add_argument(
        "--parallel-single-gpu", action="store_true",
        help="With --probe-batch, run up to 2 single-GPU jobs concurrently when >= 2 GPUs are available.",
    )
    parser.add_argument("--into", type=Path, metavar="REPORT_JSON", help="Target analysis report JSON for --import-probe.")
    parser.add_argument("--experiment-id", help="Target experiment ID for --generate-probe.")
    parser.add_argument(
        "--experiment-ids", nargs="+", metavar="EXP_ID",
        help="Ordered subset of experiment IDs to build and run.",
    )
    parser.add_argument(
        "--optimize-order", action="store_true",
        help="Optimize parallel job order by estimated duration (LPT) instead of strict input order.",
    )
    parser.add_argument(
        "--max-parallel-gpus", type=int, default=2,
        help="Max GPUs to use in parallel in run_experiments.py (default: 2).",
    )
    parser.add_argument(
        "--experiments-out", type=Path, default=Path("experiments_bundle"), metavar="DIR",
        help="Output directory for experiment scripts and unified runner.",
    )
    parser.add_argument("--probe-epochs", type=int, default=1, help="Epochs for --generate-probe (default: 1).")
    parser.add_argument("--probe-max-steps", type=int, default=20, help="Max steps per arm for --generate-probe (default: 20).")
    parser.add_argument(
        "--resume", action="store_true",
        help="With --analyze-manifest, skip papers whose analysis JSON already exists.",
    )
    parser.add_argument("--output-dir", type=Path, default=PDF_RUNS_DIR, help="Directory for Docling outputs.")
    args = parser.parse_args()

    if args.probe is not None:
        from nodes.workload_probe_node import run_probe
        from tools.kaggle_mcp import KaggleMCPError

        try:
            probe = run_probe(
                args.probe,
                args.probe_backend,
                out_dir=args.probe_out,
                kaggle_user=args.kaggle_user,
                slug=args.kaggle_slug,
                token=args.kaggle_token,
            )
        except (OSError, ValueError, KaggleMCPError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(probe, ensure_ascii=False, indent=2))
        return

    if args.probe_batch is not None:
        from nodes.workload_probe_node import run_batch_probe
        from tools.kaggle_mcp import KaggleMCPError

        try:
            batch_probe = run_batch_probe(
                args.probe_batch,
                args.probe_backend,
                out_dir=args.probe_out,
                parallel_single_gpu=args.parallel_single_gpu,
                kaggle_user=args.kaggle_user,
                slug=args.kaggle_slug,
                token=args.kaggle_token,
            )
        except (OSError, ValueError, KaggleMCPError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(batch_probe, ensure_ascii=False, indent=2))
        return

    if args.import_probe is not None:
        if args.into is None:
            parser.error("--import-probe requires --into REPORT_JSON")
        from nodes.workload_probe_node import apply_probe_to_report

        try:
            probe = json.loads(args.import_probe.read_text(encoding="utf-8"))
            report = json.loads(args.into.read_text(encoding="utf-8"))
            updated = apply_probe_to_report(report, probe)
            args.into.write_text(json.dumps(updated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps({"updated_report": str(args.into), "probe_status": probe.get("status")}, indent=2))
        return

    if args.generate_probe is not None:
        from nodes.probe_codegen_node import generate_probe_script

        try:
            report = json.loads(args.generate_probe.read_text(encoding="utf-8"))
            out_path = args.probe_out
            if out_path.suffix != ".py":
                out_path = out_path / f"probe_{args.generate_probe.stem}.py"
            result = generate_probe_script(
                report,
                out_path=out_path,
                experiment_id=args.experiment_id,
                epochs=args.probe_epochs,
                max_steps=args.probe_max_steps,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.list_experiments is not None:
        from nodes.experiment_runner_node import list_paper_experiments

        try:
            report = json.loads(args.list_experiments.read_text(encoding="utf-8"))
            experiments = list_paper_experiments(report)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(experiments, ensure_ascii=False, indent=2))
        return

    if args.build_experiments is not None:
        from nodes.experiment_runner_node import build_paper_experiment_bundle, run_experiment_bundle
        from tools.kaggle_mcp import KaggleMCPError

        try:
            report = json.loads(args.build_experiments.read_text(encoding="utf-8"))
            manifest = build_paper_experiment_bundle(
                report,
                experiment_ids=args.experiment_ids,
                out_dir=args.experiments_out,
                max_parallel_gpus=args.max_parallel_gpus,
                optimize_order=args.optimize_order,
            )
            payload = {"manifest": manifest}
            if args.probe_backend in ("local", "kaggle"):
                payload["execution"] = run_experiment_bundle(
                    manifest["runner_script"],
                    args.probe_backend,
                    out_dir=args.experiments_out,
                    kaggle_user=args.kaggle_user,
                    slug=args.kaggle_slug,
                    token=args.kaggle_token,
                )
        except (OSError, ValueError, json.JSONDecodeError, KaggleMCPError) as exc:
            parser.exit(1, f"{exc}\n")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if args.plan_analysis is not None:
        from nodes.reproduction_plan_node import reproduction_plan, rerank_plans

        plans = []
        for path in args.plan_analysis:
            try:
                plans.append(reproduction_plan(json.loads(path.read_text(encoding="utf-8"))))
            except (OSError, ValueError) as exc:
                parser.error(f"{path}: {exc}")
        print(json.dumps({"ranked_papers": rerank_plans(plans), "plans": plans}, ensure_ascii=False, indent=2))
        return

    if args.analyze_manifest is not None:
        from nodes.analysis_node import GeminiUnavailableError, analyze_manifest

        try:
            outputs = analyze_manifest(args.analyze_manifest, resume=args.resume)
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
