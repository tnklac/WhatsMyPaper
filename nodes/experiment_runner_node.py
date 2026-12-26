"""Selective paper experiment runner with parallel GPU scheduling."""

import base64
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from nodes.analysis_node import DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_TIMEOUT
from nodes.probe_codegen_node import (
    _first_github_code_url,
    _load_gemini_model,
    _validate_python_syntax,
    fetch_github_repo_context,
)
from nodes.reproduction_plan_node import reproduction_plan
from nodes.workload_probe_node import (
    TERMINAL_KAGGLE_STATUSES,
    VALID_BACKENDS,
    _classify_log_error,
    _resolve_kaggle_slug,
    _resolve_saved_ref,
)
from tools import kaggle_mcp

MULTI_GPU_PATTERN = re.compile(
    r"\b(multi[- ]?gpu|dataparallel|distributeddataparallel|ddp|2\s*x\s*gpu|2\s*gpus?|dual[- ]gpu|t4\s*x\s*2|2\s*x\s*t4)\b",
    re.IGNORECASE,
)


class GeneratedExperimentScript(BaseModel):
    script: str
    gpu_requirement: Literal[1, 2] = 1
    assumptions: list[str]
    upstream_risks: list[str]


EXPERIMENT_SYSTEM_PROMPT = """\
You are an expert ML systems engineer generating a self-contained Python experiment reproduction script for Kaggle 2x NVIDIA T4 (16 GB VRAM per GPU).

Requirements for `script`:
1. Self-contained single Python file using `argparse` with `--output-dir` (Path, required or defaulted to `./experiment_output`).
2. Before importing `transformers`, `peft`, or `datasets`, install a Kaggle `torchvision.io.VideoReader` shim so broken torchvision video extensions never crash imports. When importing `peft` without `torchao` quantization, disable incompatible `torchao` availability checks (`peft.import_utils.is_torchao_available = lambda: False` and `peft.tuners.lora.torchao.is_torchao_available = lambda: False`) to avoid Kaggle's preinstalled `torchao 0.10.0` `ImportError`.
3. If `repo_context` / `code_url` is provided, clone the upstream GitHub repo into `/tmp/<repo>` if not already present (via `subprocess.run(["git", "clone", "--depth", "1", ...])`) and add it to `sys.path`. If `code_url` is None (`repo_context` is None), generate a self-contained reproduction script grounded in the paper's `proposal` and `required_runs`.
4. Disable Weights & Biases (`os.environ["WANDB_DISABLED"] = "true"`, `os.environ["WANDB_MODE"] = "disabled"`).
5. Use `fp16` AMP (`torch.float16`), NEVER `bf16` (T4 Turing GPUs do not support native bf16). When using `fp16` AMP with PyTorch `GradScaler`, always keep model master weights and all `requires_grad=True` parameters in `torch.float32` (`model = model.float()` before PEFT/optimizer) to prevent `ValueError: Attempting to unscale FP16 gradients`.
6. Wrap execution in `try ... except torch.cuda.OutOfMemoryError:` (and general exception handling) to record `status: "oom"` or `"error"` cleanly, call `torch.cuda.empty_cache()`, and still write `<output_dir>/experiment_result.json`.
7. Write `<output_dir>/experiment_result.json` with keys: `experiment_id`, `paper_id`, `status` (`"ok"`, `"oom"`, or `"error"`), `metrics` (dict), `peak_vram_mb_per_gpu`, `elapsed_sec`, `settings_used` (dict).
8. Set `gpu_requirement` to `2` only if the experiment explicitly requires multi-GPU / DataParallel / DDP / 2x GPU, otherwise `1`.
9. Output valid, runnable Python 3.10+ code only in `script` (no markdown fences).
"""


def _raw_experiments_by_id(report: dict) -> dict[str, dict]:
    return {
        exp["id"]: exp
        for exp in report.get("experiments") or []
        if isinstance(exp, dict) and exp.get("id")
    }


def _extract_estimated_minutes(candidate: dict, raw_exp: dict) -> float | None:
    wp = candidate.get("workload_probe") or raw_exp.get("workload_probe")
    if isinstance(wp, dict):
        val = wp.get("estimated_full_minutes")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


def _infer_gpu_requirement(candidate: dict) -> int:
    text = json.dumps(
        {
            "proposals": candidate.get("proposals"),
            "reproduction_scope": candidate.get("reproduction_scope"),
            "required_runs": candidate.get("required_runs"),
        },
        ensure_ascii=False,
    )
    return 2 if MULTI_GPU_PATTERN.search(text) else 1


def list_paper_experiments(report: dict) -> list[dict]:
    """Return a clean summary list of candidate experiments from an analysis report."""
    plan = reproduction_plan(report)
    suggested_ids = set(plan.get("suggested_experiment_ids") or [])
    raw_by_id = _raw_experiments_by_id(report)

    items: list[dict] = []
    for candidate in plan.get("candidate_experiments") or []:
        exp_id = candidate["experiment_id"]
        raw_exp = raw_by_id.get(exp_id) or {}
        hw_fit_list = candidate.get("hardware_fit") or []
        hw_status = (
            hw_fit_list[0].get("status", "unknown")
            if hw_fit_list and isinstance(hw_fit_list[0], dict)
            else "unknown"
        )
        items.append({
            "experiment_id": exp_id,
            "experiment": candidate.get("experiment"),
            "importance": candidate.get("importance"),
            "suggested": exp_id in suggested_ids,
            "has_proposal": bool(candidate.get("proposals")),
            "hardware_fit": hw_status,
            "estimated_minutes": _extract_estimated_minutes(candidate, raw_exp),
            "required_runs_count": len(candidate.get("required_runs") or []),
            "code_url": _first_github_code_url(candidate),
        })
    return items


def select_experiment_subset(report: dict, experiment_ids: list[str] | None = None) -> list[dict]:
    """Validate, deduplicate, and enrich an ordered subset of experiments."""
    plan = reproduction_plan(report)
    candidates = plan.get("candidate_experiments") or []
    if not candidates:
        raise ValueError("No candidate experiments found in analysis report.")

    by_id = {c["experiment_id"]: c for c in candidates}
    raw_by_id = _raw_experiments_by_id(report)

    if experiment_ids:
        unknown = [eid for eid in experiment_ids if eid not in by_id]
        if unknown:
            raise ValueError(
                f"Unknown experiment ID(s): {unknown}. Available IDs: {list(by_id.keys())}"
            )
        chosen_ids = list(dict.fromkeys(experiment_ids))
    else:
        suggested = plan.get("suggested_experiment_ids") or []
        chosen_ids = list(dict.fromkeys(suggested)) if suggested else [candidates[0]["experiment_id"]]

    selected: list[dict] = []
    for priority, exp_id in enumerate(chosen_ids, start=1):
        candidate = by_id[exp_id]
        raw_exp = raw_by_id.get(exp_id) or {}
        selected.append({
            **candidate,
            "priority": priority,
            "gpu_requirement": _infer_gpu_requirement(candidate),
            "estimated_minutes": _extract_estimated_minutes(candidate, raw_exp),
            "code_url": _first_github_code_url(candidate),
        })
    return selected


def generate_experiment_script(
    report: dict,
    experiment_id: str,
    *,
    out_path: Path | str,
    repo_context: dict | None = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
    timeout: float = DEFAULT_GEMINI_TIMEOUT,
) -> dict:
    """Generate and syntax-check a self-contained experiment script for one experiment."""
    plan = reproduction_plan(report)
    candidates = plan.get("candidate_experiments") or []
    chosen = next((c for c in candidates if c.get("experiment_id") == experiment_id), None)
    if chosen is None:
        available = [c.get("experiment_id") for c in candidates]
        raise ValueError(f"Experiment {experiment_id!r} not found. Available: {available}")

    code_url = _first_github_code_url(chosen)
    if code_url is not None and repo_context is None:
        repo_context = fetch_github_repo_context(code_url)

    proposals = chosen.get("proposals") or []
    payload = {
        "paper_id": report.get("paper_id") or plan.get("paper_id"),
        "title": report.get("title") or plan.get("title"),
        "experiment_id": experiment_id,
        "experiment": chosen.get("experiment"),
        "code_url": code_url,
        "proposal": proposals[0] if proposals else None,
        "required_runs": chosen.get("required_runs", []),
        "reproduction_scope": chosen.get("reproduction_scope"),
        "missing_information": chosen.get("missing_information", []),
        "repo_context": repo_context,
    }

    model = _load_gemini_model(model_name, timeout)
    generated = model.with_structured_output(GeneratedExperimentScript).invoke([
        ("system", EXPERIMENT_SYSTEM_PROMPT),
        ("human", json.dumps(payload, ensure_ascii=False)),
    ])

    dest = Path(out_path)
    _validate_python_syntax(generated.script, str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(generated.script, encoding="utf-8")

    return {
        "script_path": str(dest),
        "paper_id": payload["paper_id"],
        "experiment_id": experiment_id,
        "code_url": code_url,
        "gpu_requirement": generated.gpu_requirement,
        "assumptions": generated.assumptions,
        "upstream_risks": generated.upstream_risks,
    }


_EXPERIMENT_RUNNER_TEMPLATE = '''"""Auto-generated self-contained parallel GPU experiment runner."""

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

PAPER_ID = __PAPER_ID__
MAX_PARALLEL_GPUS = __MAX_PARALLEL_GPUS__
PER_JOB_TIMEOUT_SEC = __PER_JOB_TIMEOUT_SEC__
OPTIMIZE_ORDER = __OPTIMIZE_ORDER__
JOBS = json.loads(__JOBS_JSON_STR__)


def _detect_gpu_count() -> int:
    forced = os.environ.get("EXPERIMENT_RUNNER_FORCE_GPU_COUNT", "").strip()
    if forced:
        try:
            return max(0, int(forced))
        except ValueError:
            pass
    try:
        import torch

        return int(torch.cuda.device_count())
    except Exception:
        pass
    try:
        res = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        if res.returncode == 0:
            return sum(1 for line in res.stdout.splitlines() if line.strip().startswith("GPU "))
    except Exception:
        pass
    return 0


def _tail_text(text: str, max_chars: int = 800) -> str:
    stripped = (text or "").strip()
    if len(stripped) <= max_chars:
        return stripped
    return stripped[-max_chars:]


def _classify_failure(log_text: str) -> str:
    lower = log_text.lower()
    if any(tok in lower for tok in ("modulenotfounderror", "importerror", "no module named", "cuda not available")):
        return "env_error"
    if "out of memory" in lower or "cudaerrormemoryallocation" in lower:
        return "oom"
    return "error"


def _order_jobs(jobs: list[dict]) -> list[dict]:
    if OPTIMIZE_ORDER:
        return sorted(
            jobs,
            key=lambda j: (
                -(float(j["estimated_minutes"]) if j.get("estimated_minutes") is not None else -1.0),
                int(j.get("priority", 0)),
            ),
        )
    return sorted(jobs, key=lambda j: int(j.get("priority", 0)))


def _execute_job(job: dict, work_root: Path, gpu_ids: list[str] | None) -> dict:
    exp_id = job["experiment_id"]
    script_name = job["script"]
    priority = job["priority"]
    gpu_req = job["gpu_requirement"]

    job_dir = work_root / f"{priority}_{exp_id}"
    job_out_dir = job_dir / "out"
    job_out_dir.mkdir(parents=True, exist_ok=True)

    script_file = job_dir / script_name
    script_file.write_bytes(base64.b64decode(job["source_b64"].encode("ascii")))

    env = os.environ.copy()
    gpu_assigned = ",".join(gpu_ids) if gpu_ids else None
    if gpu_assigned is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu_assigned

    cmd = [sys.executable, str(script_file), "--output-dir", str(job_out_dir)]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=PER_JOB_TIMEOUT_SEC,
            env=env,
        )
        elapsed = round(time.monotonic() - t0, 3)

        result_data = None
        result_path = job_out_dir / "experiment_result.json"
        if result_path.is_file():
            try:
                result_data = json.loads(result_path.read_text(encoding="utf-8"))
            except Exception:
                result_data = None

        stdout_tail = _tail_text(proc.stdout or "")
        stderr_tail = _tail_text(proc.stderr or "")
        combined = (proc.stderr or "") + "\\n" + (proc.stdout or "")

        if proc.returncode == 0:
            res_status = result_data.get("status") if isinstance(result_data, dict) else None
            status = res_status if res_status in ("ok", "oom", "error") else "ok"
            error = None if status == "ok" else (stderr_tail or stdout_tail or f"Reported status: {status}")
        else:
            status = _classify_failure(combined)
            error = stderr_tail or stdout_tail or f"Exited with code {proc.returncode}"

        return {
            "experiment_id": exp_id,
            "script": script_name,
            "priority": priority,
            "gpu_requirement": gpu_req,
            "gpu_assigned": gpu_assigned,
            "status": status,
            "returncode": proc.returncode,
            "elapsed_sec": elapsed,
            "result": result_data,
            "error": error,
            "stdout_tail": stdout_tail,
            "stderr_tail": stderr_tail,
        }
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.monotonic() - t0, 3)
        out_raw = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_raw = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        stderr_tail = _tail_text(err_raw)
        return {
            "experiment_id": exp_id,
            "script": script_name,
            "priority": priority,
            "gpu_requirement": gpu_req,
            "gpu_assigned": gpu_assigned,
            "status": "timeout",
            "returncode": None,
            "elapsed_sec": elapsed,
            "result": None,
            "error": stderr_tail or f"Timed out after {PER_JOB_TIMEOUT_SEC}s",
            "stdout_tail": _tail_text(out_raw),
            "stderr_tail": stderr_tail,
        }


def main() -> None:
    default_out = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
    parser = argparse.ArgumentParser(description="Run bundled paper experiments.")
    parser.add_argument("--output-dir", type=Path, default=default_out)
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.gettempdir()) / "experiment_runner_jobs"
    work_root.mkdir(parents=True, exist_ok=True)

    detected_gpus = _detect_gpu_count()
    effective_gpus = min(detected_gpus, max(0, MAX_PARALLEL_GPUS))
    ordered_jobs = _order_jobs(JOBS)

    t_start = time.monotonic()
    results: list[dict | None] = [None] * len(ordered_jobs)

    if effective_gpus == 0:
        for idx, job in enumerate(ordered_jobs):
            results[idx] = _execute_job(job, work_root, None)
    else:
        free_gpus = [str(i) for i in range(effective_gpus)]
        cond = threading.Condition()
        threads: list[threading.Thread] = []

        def _worker(idx: int, job: dict, assigned: list[str]) -> None:
            try:
                results[idx] = _execute_job(job, work_root, assigned)
            finally:
                with cond:
                    free_gpus.extend(assigned)
                    free_gpus.sort(key=int)
                    cond.notify_all()

        for idx, job in enumerate(ordered_jobs):
            needed = min(max(1, int(job.get("gpu_requirement", 1))), effective_gpus)
            with cond:
                while len(free_gpus) < needed:
                    cond.wait()
                assigned = [free_gpus.pop(0) for _ in range(needed)]
            t = threading.Thread(target=_worker, args=(idx, job, assigned), daemon=True)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

    total_elapsed = round(time.monotonic() - t_start, 3)
    report = {
        "paper_id": PAPER_ID,
        "gpu_count": detected_gpus,
        "max_parallel_gpus": MAX_PARALLEL_GPUS,
        "optimize_order": OPTIMIZE_ORDER,
        "total_elapsed_sec": total_elapsed,
        "jobs": [r for r in results if r is not None],
    }
    report_path = out_dir / "experiments_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")

    print("=== EXPERIMENTS_REPORT ===")
    print(json.dumps({"report_path": str(report_path), "total_elapsed_sec": total_elapsed, "jobs": len(report["jobs"])}, indent=2))


if __name__ == "__main__":
    main()
'''


def build_optimized_experiment_runner(
    jobs: list[dict],
    *,
    max_parallel_gpus: int = 2,
    per_job_timeout_sec: int = 3600,
    optimize_order: bool = False,
    paper_id: str | None = None,
) -> str:
    """Build a self-contained Python runner script with parallel GPU scheduling."""
    encoded_jobs = []
    for idx, job in enumerate(jobs, start=1):
        script_path = Path(job["script_path"])
        source_b64 = base64.b64encode(script_path.read_bytes()).decode("ascii")
        encoded_jobs.append({
            "experiment_id": job["experiment_id"],
            "script": script_path.name,
            "gpu_requirement": int(job.get("gpu_requirement", 1)),
            "estimated_minutes": job.get("estimated_minutes"),
            "priority": int(job.get("priority", idx)),
            "source_b64": source_b64,
        })
    return (
        _EXPERIMENT_RUNNER_TEMPLATE
        .replace("__PAPER_ID__", repr(paper_id))
        .replace("__MAX_PARALLEL_GPUS__", repr(int(max_parallel_gpus)))
        .replace("__PER_JOB_TIMEOUT_SEC__", repr(int(per_job_timeout_sec)))
        .replace("__OPTIMIZE_ORDER__", repr(bool(optimize_order)))
        .replace("__JOBS_JSON_STR__", repr(json.dumps(encoded_jobs, ensure_ascii=False)))
    )


def build_paper_experiment_bundle(
    report: dict,
    *,
    experiment_ids: list[str] | None = None,
    out_dir: Path | str,
    generate_fn=None,
    repo_context: dict | None = None,
    max_parallel_gpus: int = 2,
    per_job_timeout_sec: int = 3600,
    optimize_order: bool = False,
    model_name: str = DEFAULT_GEMINI_MODEL,
    timeout: float = DEFAULT_GEMINI_TIMEOUT,
) -> dict:
    """Select an experiment subset, generate scripts, and bundle run_experiments.py."""
    selected = select_experiment_subset(report, experiment_ids)

    first_code_url = next((exp.get("code_url") for exp in selected if exp.get("code_url")), None)
    if repo_context is None and first_code_url is not None:
        repo_context = fetch_github_repo_context(first_code_url)

    out_path = Path(out_dir)
    scripts_dir = out_path / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    gen = generate_fn or generate_experiment_script
    runner_jobs: list[dict] = []
    manifest_jobs: list[dict] = []

    for exp in selected:
        idx = exp["priority"]
        exp_id = exp["experiment_id"]
        script_path = scripts_dir / f"{idx}_{exp_id}.py"
        meta = gen(
            report,
            exp_id,
            out_path=script_path,
            repo_context=repo_context,
            model_name=model_name,
            timeout=timeout,
        )
        gpu_req = max(int(exp.get("gpu_requirement", 1)), int(meta.get("gpu_requirement", 1)))
        runner_jobs.append({
            "experiment_id": exp_id,
            "script_path": script_path,
            "gpu_requirement": gpu_req,
            "estimated_minutes": exp.get("estimated_minutes"),
            "priority": idx,
        })
        manifest_jobs.append({
            "experiment_id": exp_id,
            "script_path": str(script_path),
            "priority": idx,
            "gpu_requirement": gpu_req,
            "estimated_minutes": exp.get("estimated_minutes"),
            "code_url": exp.get("code_url"),
            "assumptions": meta.get("assumptions", []),
            "upstream_risks": meta.get("upstream_risks", []),
        })

    runner_source = build_optimized_experiment_runner(
        runner_jobs,
        max_parallel_gpus=max_parallel_gpus,
        per_job_timeout_sec=per_job_timeout_sec,
        optimize_order=optimize_order,
        paper_id=report.get("paper_id"),
    )
    runner_path = out_path / "run_experiments.py"
    _validate_python_syntax(runner_source, str(runner_path))
    runner_path.write_text(runner_source, encoding="utf-8")

    manifest = {
        "paper_id": report.get("paper_id"),
        "title": report.get("title"),
        "runner_script": str(runner_path),
        "out_dir": str(out_path),
        "optimize_order": optimize_order,
        "max_parallel_gpus": max_parallel_gpus,
        "selected_experiments": [exp["experiment_id"] for exp in selected],
        "jobs": manifest_jobs,
    }
    (out_path / "bundle_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def run_experiment_bundle(
    runner_script: Path | str,
    backend: str = "export_only",
    *,
    out_dir: Path | str,
    kaggle_user: str | None = None,
    slug: str | None = None,
    token: str | None = None,
    timeout_sec: int = 7200,
    poll_sec: int = 15,
) -> dict:
    """Execute or export a bundled run_experiments.py script via export_only, local, or kaggle."""
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}. Expected one of {VALID_BACKENDS}.")
    runner_path = Path(runner_script)
    if not runner_path.is_file():
        raise FileNotFoundError(f"Runner script not found: {runner_path}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if backend == "export_only":
        return {
            "backend": "export_only",
            "status": "exported",
            "runner_script": str(runner_path),
            "out_dir": str(out_path),
        }

    if backend == "local":
        cmd = [sys.executable, str(runner_path), "--output-dir", str(out_path)]
        cmd_str = " ".join(cmd)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return {"backend": "local", "status": "timeout", "source": cmd_str, "jobs": []}

        log_text = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        (out_path / "local_experiments.log").write_text(log_text, encoding="utf-8")
        report_path = out_path / "experiments_report.json"
        if report_path.is_file():
            raw = json.loads(report_path.read_text(encoding="utf-8"))
            return {"backend": "local", "status": "ok", "source": cmd_str, "report_path": str(report_path), **raw}
        status = _classify_log_error(log_text) if proc.returncode != 0 else "error"
        return {"backend": "local", "status": status, "source": cmd_str, "jobs": []}

    user, kernel_slug, full_slug = _resolve_kaggle_slug(runner_path, kaggle_user, slug)
    title = kernel_slug.replace("-", " ").title()
    runner_source = runner_path.read_text(encoding="utf-8")
    save_resp = kaggle_mcp.save_notebook(full_slug, title, runner_source, token=token)
    user, kernel_slug, full_slug, version_label = _resolve_saved_ref(save_resp, user, kernel_slug)

    deadline = time.monotonic() + timeout_sec
    last_status = "QUEUED"
    while True:
        status_resp = kaggle_mcp.session_status(user, kernel_slug, version_label=version_label, token=token)
        last_status = str(status_resp.get("status", "")).upper()
        if last_status in TERMINAL_KAGGLE_STATUSES:
            break
        if time.monotonic() >= deadline:
            return {"backend": "kaggle", "status": "pending", "source": full_slug, "jobs": []}
        time.sleep(poll_sec)

    output_resp = kaggle_mcp.session_output(user, kernel_slug, version_label=version_label, token=token)
    log_text = output_resp.get("log") or ""
    if log_text:
        (out_path / f"{kernel_slug}.log").write_text(log_text, encoding="utf-8")

    downloaded_paths: list[Path] = []
    for file_entry in output_resp.get("files") or []:
        url = file_entry.get("url")
        file_name = file_entry.get("file_name") or file_entry.get("fileName")
        if url and file_name:
            dest = out_path / Path(file_name).name
            kaggle_mcp.download(url, dest)
            downloaded_paths.append(dest)

    report_path = next(
        (p for p in downloaded_paths if p.name == "experiments_report.json" and p.is_file()),
        None,
    )
    if report_path is not None:
        raw = json.loads(report_path.read_text(encoding="utf-8"))
        return {"backend": "kaggle", "status": "ok", "source": full_slug, "report_path": str(report_path), **raw}

    status = _classify_log_error(log_text) if last_status != "COMPLETE" or log_text else "error"
    return {"backend": "kaggle", "status": status, "source": full_slug, "jobs": []}
