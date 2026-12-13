# Paper Search

Find research papers using OpenAlex with topic, venue, and year filters. Optionally, use Docling to convert the selected PDFs to Markdown and JSON.

## Directory structure

```text
.
├── main.py                   # Search API and CLI with optional PDF parsing
├── nodes/
│   ├── paper_search_node.py  # Validates search input and calls OpenAlex
│   ├── analysis_node.py      # Extracts reproduction evidence from parsed papers
│   └── pdf_parse_node.py     # Fetches PDFs and exports parsed content with Docling
├── tools/
│   └── search_openalex.py    # Paper search tool with venue and year filters
├── parsed_papers/            # Created when running with --parse-pdfs
│   └── nlp-peft-*/           # Example search run
│       ├── manifest.json     # PDF sources, parse status, page and table counts
│       ├── *.md              # Readable parsed content
│       └── *.json            # Document structure and page locations
├── src/project2/             # Project's Python package
├── pyproject.toml            # Dependencies, including the pdf extra for Docling
├── requirements.txt          # Dependencies for paper search
└── uv.lock                   # Dependency versions locked by uv
```

## Quick start

The project uses Python 3.14. You can set the optional `OPENALEX_API_KEY` in a `.env` file at the project root.

```bash
uv run main.py --field NLP --topic peft --conference ACL --start-year 2023 --end-year 2025
```

To search for papers and parse their PDFs in the same run, use the following command.

```bash
uv run --extra pdf main.py \
  --field NLP --topic peft --conference ACL --start-year 2023 --end-year 2025 \
  --parse-pdfs
```

## Search API

Start the local API with `uv run uvicorn main:app`. Use `GET /papers/topics` to list task and method choices by field. Send a JSON body to `POST /papers/search`, or try it at `http://127.0.0.1:8000/docs`.

```json
{
  "field": "NLP",
  "topic": "peft",
  "venue": {"type": "conference", "name": "ACL"},
  "start_year": 2023,
  "end_year": 2025,
  "top_k": 10
}
```

Choose one of `ML`, `CV`, `NLP`, and `mmAI` as the field. The topic can be a listed task or method, or a custom phrase. Year and venue filters are optional. The response includes the fixed reproduction target of two NVIDIA T4 GPUs with 16 GB of VRAM each.

Field and topic searches require a match for the selected field in the OpenAlex title, abstract, or keywords and a match for the topic in its broader search index. Four additional queries look for hardware, memory, compute cost, or experimental details such as `"experimental setup"` and `"batch size"`. The search takes turns across all five lists in rank order and deduplicates by OpenAlex Work ID. Each returned paper includes `retrieval_ranks` showing its rank in each list that found it. An `experiments` rank records a keyword match. Verifying original experiments requires checking the paper. `top_k` caps the combined candidate list before PDF parsing.

For a single OpenAlex keyword search, send `query` on its own or use the positional CLI query.

Search skips works marked as `review` by OpenAlex and titles that explicitly introduce a survey or review, such as `A Survey on …` or `A Review from …`. It takes the next eligible candidates and reads further OpenAlex pages when needed to fill `top_k`.

## Supply a PDF manually

Start the API with `uv run --extra pdf uvicorn main:app` on Linux. For a run saved under `parsed_papers/`, use `GET /papers/runs/{run_id}` to get each paper's status, `pdf_links`, and `landing_page_url`. The run ID is the name of the directory containing `manifest.json`. Open a link for an unresolved paper and download the PDF.

Send the downloaded file as the request body for the matching OpenAlex Work ID. The API runs Docling and updates that entry in the existing manifest.

```bash
curl --fail-with-body -X POST \
  -H 'Content-Type: application/pdf' --data-binary @paper.pdf \
  'http://127.0.0.1:8000/papers/runs/<run_id>/W123456789/pdf'
```

## Analyze parsed papers

Set `GOOGLE_API_KEY` in the project root's `.env` file to enable this step. Use an existing PDF parsing manifest to analyze the papers with Gemini.

```bash
uv run --extra analysis main.py --analyze-manifest parsed_papers/run-imrdqjlx/manifest.json
```

Use the manifest path from your own parsing run. Reports are saved in its `analysis/` directory. The CLI assesses each experiment against the fixed target of two NVIDIA T4 GPUs with 16 GB of VRAM each. Links are extracted from the paper and marked as unverified.

Use saved reports with contribution links to shortlist reproduction experiments without calling Gemini.

```bash
uv run main.py --plan-analysis path/to/analysis/report.json
```

Analysis extracts structured reproduction proposals in the same Gemini call as contributions and experiment links. Each proposal includes the claim being tested, the model, dataset, metric, comparison runs, reported settings, proposed changes, and missing information.

The planning JSON includes proposals from the saved report alongside linked candidates and a suggested review order. Reports created before proposal extraction can still be shortlisted. Review each link's evidence scope when deciding which runs are sufficient.

## Quick notes

- `--top-k` defaults to 10. The search may return fewer papers if fewer match.
- Each parsing run creates a separate directory named after the field and topic, keyword query, or venue, with a unique suffix. For example, `--field NLP --topic peft` creates `parsed_papers/nlp-peft-*/`. Use `--output-dir` to change the output location.
- If the initial PDF URLs are missing or fail, the parser looks up the exact DOI in OpenAlex and Crossref and tries the PDF links they list. The manifest records failed attempts and the source that worked.
- Open the Markdown files to read section headings, paragraphs, and tables. Use the JSON files to locate content on the source pages. Figures and charts appear as placeholders in Markdown.
- The current workflow covers paper search, PDF parsing, and experiment analysis. Reranking papers by reproducibility is the next step.
