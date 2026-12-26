"""Pure-LLM probe script generator and repairer from saved analysis reports."""

import base64
import json
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from nodes.analysis_node import DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_TIMEOUT, _ssl_context
from nodes.reproduction_plan_node import reproduction_plan

TRAIN_FILE_PATTERN = re.compile(r"(train|run|finetune|glue|pissa|lora|main)", re.IGNORECASE)
GITHUB_HOSTS = {"github.com", "www.github.com"}


class GeneratedProbeScript(BaseModel):
    script: str
    assumptions: list[str]
    upstream_risks: list[str]


def parse_github_repo(url: str) -> tuple[str, str] | None:
    """Extract (owner, repo) from a GitHub URL, stripping .git and trailing paths."""
    raw = (url or "").strip()
    if not raw:
        return None
    if not raw.lower().startswith(("http://", "https://")):
        if raw.lower().startswith(("github.com/", "www.github.com/")):
            raw = f"https://{raw}"
        else:
            return None
    parts = urlsplit(raw)
    if (parts.hostname or "").lower() not in GITHUB_HOSTS:
        return None
    segments = [seg for seg in parts.path.strip("/").split("/") if seg]
    if len(segments) < 2:
        return None
    owner, repo = segments[0], segments[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo:
        return None
    return owner, repo


def _github_get(url: str, timeout: float, *, accept: str = "application/vnd.github+json") -> bytes:
    request = Request(
        url,
        headers={
            "User-Agent": "WhatsMyPaper/0.1",
            "Accept": accept,
        },
    )
    with urlopen(request, timeout=timeout, context=_ssl_context()) as response:
        return response.read()


def _fetch_entry_text(entry: dict, timeout: float) -> str | None:
    download_url = entry.get("download_url")
    if download_url:
        try:
            return _github_get(download_url, timeout, accept="text/plain").decode("utf-8", errors="replace")
        except (HTTPError, URLError, TimeoutError, OSError):
            return None
    content = entry.get("content")
    if isinstance(content, str) and entry.get("encoding") == "base64":
        try:
            return base64.b64decode(content).decode("utf-8", errors="replace")
        except ValueError:
            return None
    return None


def fetch_github_repo_context(
    repo_url: str,
    *,
    max_chars: int = 35_000,
    timeout: float = 15.0,
) -> dict:
    """Fetch README, dependency manifests, and up to 3 relevant Python scripts from GitHub."""
    parsed = parse_github_repo(repo_url)
    if parsed is None:
        raise ValueError(f"Invalid GitHub repository URL: {repo_url!r}")
    owner, repo = parsed
    api_base = f"https://api.github.com/repos/{owner}/{repo}/contents"
    root_entries = json.loads(_github_get(api_base, timeout).decode("utf-8"))
    if not isinstance(root_entries, list):
        root_entries = []

    by_lower = {
        entry["name"].lower(): entry
        for entry in root_entries
        if isinstance(entry, dict) and entry.get("type") == "file" and entry.get("name")
    }

    selected: list[dict] = []
    for name in ("readme.md", "readme.rst", "readme.txt", "requirements.txt", "pyproject.toml"):
        if name in by_lower:
            selected.append(by_lower[name])

    py_candidates = [
        entry
        for entry in root_entries
        if isinstance(entry, dict)
        and entry.get("type") == "file"
        and entry.get("name", "").endswith(".py")
        and TRAIN_FILE_PATTERN.search(entry["name"])
    ]

    has_scripts_dir = any(
        isinstance(entry, dict) and entry.get("type") == "dir" and entry.get("name") == "scripts"
        for entry in root_entries
    )
    if has_scripts_dir and len(py_candidates) < 3:
        try:
            scripts_entries = json.loads(_github_get(f"{api_base}/scripts", timeout).decode("utf-8"))
            if isinstance(scripts_entries, list):
                for entry in scripts_entries:
                    if (
                        isinstance(entry, dict)
                        and entry.get("type") == "file"
                        and entry.get("name", "").endswith(".py")
                        and TRAIN_FILE_PATTERN.search(entry["name"])
                    ):
                        py_candidates.append(entry)
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError):
            pass

    selected.extend(py_candidates[:3])

    files: dict[str, str] = {}
    remaining = max(0, max_chars)
    truncated = False
    seen_paths: set[str] = set()

    for entry in selected:
        path = entry.get("path") or entry.get("name")
        if not path or path in seen_paths:
            continue
        seen_paths.add(path)
        if remaining <= 0:
            truncated = True
            break
        text = _fetch_entry_text(entry, timeout)
        if text is None:
            continue
        if len(text) > remaining:
            files[path] = text[:remaining]
            remaining = 0
            truncated = True
        else:
            files[path] = text
            remaining -= len(text)

    return {
        "repo_url": f"https://github.com/{owner}/{repo}",
        "owner": owner,
        "repo": repo,
        "files": files,
        "truncated": truncated,
    }


def _first_github_code_url(candidate: dict) -> str | None:
    for artifact in candidate.get("artifacts", []):
        if artifact.get("kind") == "code":
            parsed = parse_github_repo(artifact.get("location", ""))
            if parsed is not None:
                return f"https://github.com/{parsed[0]}/{parsed[1]}"
    return None


def select_probe_target(report: dict, experiment_id: str | None = None) -> dict:
    """Select the target experiment, proposal, and GitHub code URL from an analysis report."""
    plan = reproduction_plan(report)
    candidates = plan.get("candidate_experiments", [])

    if experiment_id is not None:
        chosen = next((c for c in candidates if c.get("experiment_id") == experiment_id), None)
        if chosen is None:
            raise ValueError(f"Experiment {experiment_id!r} not found in reproduction plan.")
        code_url = _first_github_code_url(chosen)
        if code_url is None:
            raise ValueError(f"Experiment {experiment_id!r} has no GitHub code artifact.")
    else:
        suggested = plan.get("suggested_experiment_ids") or []
        order = {exp_id: idx for idx, exp_id in enumerate(suggested)}
        ordered = sorted(candidates, key=lambda c: order.get(c.get("experiment_id"), len(order)))

        with_proposal = [c for c in ordered if c.get("proposals") and _first_github_code_url(c)]
        with_code = [c for c in ordered if _first_github_code_url(c)]
        if with_proposal:
            chosen = with_proposal[0]
        elif with_code:
            chosen = with_code[0]
        else:
            raise ValueError("No candidate experiment with a GitHub code artifact found in report.")
        code_url = _first_github_code_url(chosen)

    proposals = chosen.get("proposals") or []
    return {
        "paper_id": report.get("paper_id") or plan.get("paper_id"),
        "title": report.get("title") or plan.get("title"),
        "experiment_id": chosen["experiment_id"],
        "experiment": chosen.get("experiment"),
        "code_url": code_url,
        "proposal": proposals[0] if proposals else None,
        "reproduction_scope": chosen.get("reproduction_scope"),
        "missing_information": chosen.get("missing_information", []),
        "hardware_options": report.get("hardware_options", []),
    }


PROBE_SYSTEM_PROMPT = """\
You are an expert ML systems engineer generating a self-contained Python workload probe script for Kaggle T4x2 (16 GB VRAM per GPU).

Requirements for `script`:
1. Self-contained single Python file using `argparse` with `--output-dir` (Path, required or defaulted to `./probe_output`).
2. Before importing `transformers`, `peft`, or `datasets`, install a Kaggle `torchvision.io.VideoReader` shim so broken torchvision video extensions never crash imports. When importing `peft` without `torchao` quantization, disable incompatible `torchao` availability checks (`peft.import_utils.is_torchao_available = lambda: False` and `peft.tuners.lora.torchao.is_torchao_available = lambda: False`) to avoid Kaggle's preinstalled `torchao 0.10.0` `ImportError`.
3. Clone the upstream GitHub repo into `/tmp/<repo>` if not already present (via `subprocess.run(["git", "clone", "--depth", "1", ...])`) and add it to `sys.path`.
4. Disable Weights & Biases (`os.environ["WANDB_DISABLED"] = "true"`, `os.environ["WANDB_MODE"] = "disabled"`).
5. Use `fp16` AMP (`torch.float16`), NEVER `bf16` (T4 Turing GPUs do not support native bf16). When using `fp16` AMP with PyTorch `GradScaler`, always keep model master weights and all `requires_grad=True` parameters in `torch.float32` (`model = model.float()` before PEFT/optimizer) to prevent `ValueError: Attempting to unscale FP16 gradients`.
6. Track per-GPU VRAM for each arm using `torch.cuda.reset_peak_memory_stats()`, `torch.cuda.max_memory_allocated()`, `torch.cuda.max_memory_reserved()`, and `nvidia-smi --query-gpu=memory.used --format=csv,nounits,noheader`.
7. Measure step timing and compute `mean_sec_per_step` and `estimated_full_minutes` for each arm.
8. Wrap each arm in `try ... except torch.cuda.OutOfMemoryError:` to record `status: "oom"` cleanly, call `torch.cuda.empty_cache()`, and continue.
9. Write `<output_dir>/probe_report.json` compatible with `normalize_probe()`:
   - Top-level keys: `experiment`, `paper_id`, `experiment_id`, `proposal_id` (if available), `environment` (`gpu_count`, `gpus` list of `{name, total_vram_mb}`), `settings_provenance` (`reported_in_paper` dict vs `pilot_chosen` dict), `arms` (list of dicts with `name`, `status` in `{"ok", "oom", "error"}`, `peak_vram_allocated_mb_per_gpu`, `peak_vram_reserved_mb_per_gpu`, `nvidia_smi_peak_mb_per_gpu`, `mean_sec_per_step`, `estimated_full_minutes`).
10. Output valid, runnable Python 3.10+ code only in `script` (no markdown fences).
"""


def _validate_python_syntax(source: str, filename: str) -> None:
    try:
        compile(source, filename, "exec")
    except SyntaxError as exc:
        raise ValueError(f"Generated probe script has invalid Python syntax: {exc}") from exc


def _load_gemini_model(model_name: str, timeout: float) -> ChatGoogleGenerativeAI:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    return ChatGoogleGenerativeAI(
        model=model_name,
        thinking_level="medium",
        max_retries=3,
        timeout=timeout,
    )


def generate_probe_script(
    report: dict,
    *,
    out_path: Path | str,
    experiment_id: str | None = None,
    repo_context: dict | None = None,
    epochs: int = 1,
    max_steps: int | None = 20,
    model_name: str = DEFAULT_GEMINI_MODEL,
    timeout: float = DEFAULT_GEMINI_TIMEOUT,
) -> dict:
    """Generate and syntax-check a self-contained workload probe script from an analysis report."""
    target = select_probe_target(report, experiment_id=experiment_id)
    if repo_context is None:
        repo_context = fetch_github_repo_context(target["code_url"])

    payload = {
        "target": target,
        "pilot_limits": {"epochs": epochs, "max_steps": max_steps},
        "repo_context": repo_context,
    }
    model = _load_gemini_model(model_name, timeout)
    generated = model.with_structured_output(GeneratedProbeScript).invoke([
        ("system", PROBE_SYSTEM_PROMPT),
        ("human", json.dumps(payload, ensure_ascii=False)),
    ])

    dest = Path(out_path)
    _validate_python_syntax(generated.script, str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(generated.script, encoding="utf-8")

    return {
        "script_path": str(dest),
        "paper_id": target["paper_id"],
        "experiment_id": target["experiment_id"],
        "code_url": target["code_url"],
        "assumptions": generated.assumptions,
        "upstream_risks": generated.upstream_risks,
    }


def repair_probe_script(
    script_path: Path | str,
    error_log: str,
    *,
    model_name: str = DEFAULT_GEMINI_MODEL,
    timeout: float = DEFAULT_GEMINI_TIMEOUT,
) -> dict:
    """Repair an existing probe script using the tail of an error log."""
    dest = Path(script_path)
    existing_script = dest.read_text(encoding="utf-8")
    tail_log = error_log[-4000:]

    model = _load_gemini_model(model_name, timeout)
    repaired = model.with_structured_output(GeneratedProbeScript).invoke([
        ("system", PROBE_SYSTEM_PROMPT + "\nFix the failing probe script based on the provided error log while preserving all probe_report.json requirements."),
        ("human", json.dumps({"existing_script": existing_script, "error_log_tail": tail_log}, ensure_ascii=False)),
    ])

    _validate_python_syntax(repaired.script, str(dest))
    dest.write_text(repaired.script, encoding="utf-8")

    return {
        "script_path": str(dest),
        "assumptions": repaired.assumptions,
        "upstream_risks": repaired.upstream_risks,
    }
