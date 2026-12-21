"""Workload prober with Kaggle MCP, local, and export_only backends."""

import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from nodes.paper_search_node import Hardware, TARGET_HARDWARE
from tools import kaggle_mcp

VALID_BACKENDS = ("kaggle", "local", "export_only")
TERMINAL_KAGGLE_STATUSES = {"COMPLETE", "ERROR", "CANCELLED"}


def _target_hw_dict(target_hardware: Hardware | dict | None = None) -> dict:
    if target_hardware is None:
        hw = TARGET_HARDWARE
        return {
            "device": hw.device,
            "count": hw.count,
            "vram_gb_per_device": hw.vram_gb_per_device,
        }
    if isinstance(target_hardware, Hardware):
        return {
            "device": target_hardware.device,
            "count": target_hardware.count,
            "vram_gb_per_device": target_hardware.vram_gb_per_device,
        }
    return {
        "device": target_hardware.get("device", TARGET_HARDWARE.device),
        "count": target_hardware.get("count", TARGET_HARDWARE.count),
        "vram_gb_per_device": target_hardware.get("vram_gb_per_device", TARGET_HARDWARE.vram_gb_per_device),
    }


def _extract_vram_values(mapping: object) -> list[float]:
    if not isinstance(mapping, dict):
        return []
    values: list[float] = []
    for item in mapping.values():
        if isinstance(item, (int, float)):
            values.append(float(item))
        elif isinstance(item, dict) and isinstance(item.get("peak_used_mb"), (int, float)):
            values.append(float(item["peak_used_mb"]))
    return values


def _extract_measured_hardware(raw_report: dict) -> dict | None:
    env = raw_report.get("environment")
    if not isinstance(env, dict):
        return None
    gpus = env.get("gpus") or []
    gpu_count = env.get("gpu_count") if env.get("gpu_count") is not None else len(gpus)
    if not gpus and not gpu_count:
        return None
    return {
        "gpu_count": gpu_count,
        "gpus": [
            {
                "name": gpu.get("name"),
                "total_vram_mb": gpu.get("total_vram_mb"),
            }
            for gpu in gpus
            if isinstance(gpu, dict)
        ],
    }


def normalize_probe(
    raw_report: dict,
    *,
    backend: str = "local",
    target_hardware: Hardware | dict | None = None,
    source: str | dict | None = None,
) -> dict:
    """Convert a pilot report (e.g. run_rosa_pilot.py output) into the unified workload_probe schema."""
    target = _target_hw_dict(target_hardware)
    target_vram_gb = target.get("vram_gb_per_device")
    target_vram_mb = float(target_vram_gb) * 1024.0 if target_vram_gb is not None else None

    arms = [arm for arm in raw_report.get("arms", []) if isinstance(arm, dict)]

    vram_samples: list[float] = []
    step_times: list[float] = []
    est_minutes: list[float] = []
    for arm in arms:
        smi_vals = _extract_vram_values(arm.get("nvidia_smi_peak_mb_per_gpu"))
        alloc_vals = _extract_vram_values(arm.get("peak_vram_allocated_mb_per_gpu"))
        vram_samples.extend(smi_vals or alloc_vals)
        if isinstance(arm.get("mean_sec_per_step"), (int, float)):
            step_times.append(float(arm["mean_sec_per_step"]))
        est = arm.get("estimated_10_epoch_minutes")
        if est is None:
            est = arm.get("estimated_full_minutes")
        if isinstance(est, (int, float)):
            est_minutes.append(float(est))

    if not vram_samples and isinstance(raw_report.get("peak_vram_mb_per_gpu"), (int, float)):
        vram_samples.append(float(raw_report["peak_vram_mb_per_gpu"]))
    if not step_times and isinstance(raw_report.get("sec_per_step"), (int, float)):
        step_times.append(float(raw_report["sec_per_step"]))
    if not est_minutes and isinstance(raw_report.get("estimated_full_minutes"), (int, float)):
        est_minutes.append(float(raw_report["estimated_full_minutes"]))

    peak_vram_mb = round(max(vram_samples), 1) if vram_samples else None
    sec_per_step = round(max(step_times), 4) if step_times else None
    estimated_full_minutes = round(max(est_minutes), 2) if est_minutes else None

    if arms:
        arm_statuses = [str(arm.get("status", "")).lower() for arm in arms]
        if any("oom" in s for s in arm_statuses):
            status = "oom"
        elif any(s == "env_error" for s in arm_statuses):
            status = "env_error"
        elif any(s not in ("ok", "fits") for s in arm_statuses):
            status = "error"
        elif peak_vram_mb is not None and target_vram_mb is not None and peak_vram_mb > target_vram_mb:
            status = "oom"
        else:
            status = "fits"
    else:
        status = raw_report.get("status", "error")

    return {
        "backend": backend,
        "paper_id": raw_report.get("paper_id"),
        "experiment_id": raw_report.get("experiment_id"),
        "proposal_id": raw_report.get("proposal_id"),
        "status": status,
        "target_hardware": target,
        "measured_hardware": _extract_measured_hardware(raw_report) or raw_report.get("measured_hardware"),
        "peak_vram_mb_per_gpu": peak_vram_mb,
        "sec_per_step": sec_per_step,
        "estimated_full_minutes": estimated_full_minutes,
        "settings_provenance": raw_report.get("settings_provenance"),
        "source": source,
    }


def _find_report_json(out_dir: Path) -> Path | None:
    candidates = sorted(
        path for path in out_dir.glob("*.json")
        if path.name != "workload_probe.json" and path.is_file()
    )
    for path in candidates:
        if "report" in path.stem.lower():
            return path
    return candidates[0] if candidates else None


def _classify_log_error(log_text: str) -> str:
    lower = log_text.lower()
    if any(tok in lower for tok in ("modulenotfounderror", "importerror", "no module named", "cuda not available")):
        return "env_error"
    if "out of memory" in lower or "cudaerrormemoryallocation" in lower:
        return "oom"
    return "error"


def _write_probe(out_dir: Path, probe: dict) -> dict:
    (out_dir / "workload_probe.json").write_text(
        json.dumps(probe, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return probe


def _empty_probe(backend: str, status: str, source: str | dict) -> dict:
    return {
        "backend": backend,
        "paper_id": None,
        "experiment_id": None,
        "proposal_id": None,
        "status": status,
        "target_hardware": _target_hw_dict(),
        "measured_hardware": None,
        "peak_vram_mb_per_gpu": None,
        "sec_per_step": None,
        "estimated_full_minutes": None,
        "settings_provenance": None,
        "source": source,
    }


def _run_export_only(script_path: Path, out_dir: Path) -> dict:
    copied = out_dir / script_path.name
    if script_path.resolve() != copied.resolve():
        shutil.copy2(script_path, copied)
    readme = (
        f"# Workload Probe Export: {script_path.name}\n\n"
        "## Option 1: Run on Kaggle\n"
        "1. Create a new Kaggle Notebook (or Script) and upload/paste "
        f"`{script_path.name}`.\n"
        "2. In Settings -> Accelerator, select **GPU T4 x2**.\n"
        "3. In Settings -> Internet, turn **Internet On**.\n"
        "4. Click **Save Version -> Save & Run All**.\n"
        "5. Download the generated JSON report and import it with:\n"
        "   `python main.py --import-probe <report.json> --into <analysis_report.json>`\n\n"
        "## Option 2: Run Locally\n"
        "```bash\n"
        f"python {script_path.name} --output-dir .\n"
        "```\n"
    )
    (out_dir / "README_RUN.md").write_text(readme, encoding="utf-8")
    return _write_probe(out_dir, _empty_probe("export_only", "exported", str(out_dir)))


def _run_local(script_path: Path, out_dir: Path, *, timeout_sec: int) -> dict:
    cmd = [sys.executable, str(script_path), "--output-dir", str(out_dir)]
    cmd_str = " ".join(cmd)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        return _write_probe(out_dir, _empty_probe("local", "error", cmd_str))

    log_text = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    (out_dir / "local_probe.log").write_text(log_text, encoding="utf-8")

    report_path = _find_report_json(out_dir)
    if report_path is not None:
        raw_report = json.loads(report_path.read_text(encoding="utf-8"))
        return _write_probe(out_dir, normalize_probe(raw_report, backend="local", source=cmd_str))

    status = _classify_log_error(log_text) if proc.returncode != 0 else "error"
    return _write_probe(out_dir, _empty_probe("local", status, cmd_str))


def _resolve_kaggle_slug(script_path: Path, kaggle_user: str | None, slug: str | None) -> tuple[str, str, str]:
    if slug and "/" in slug:
        user, kernel_slug = slug.split("/", 1)
        return user, kernel_slug, slug
    if not kaggle_user:
        raise ValueError("kaggle_user is required for the kaggle backend (or pass slug as 'user/kernel-slug').")
    kernel_slug = slug or script_path.stem.replace("_", "-")
    return kaggle_user, kernel_slug, f"{kaggle_user}/{kernel_slug}"


def _run_kaggle(
    script_path: Path,
    out_dir: Path,
    *,
    kaggle_user: str | None,
    slug: str | None,
    token: str | None,
    timeout_sec: int,
    poll_sec: int,
) -> dict:
    user, kernel_slug, full_slug = _resolve_kaggle_slug(script_path, kaggle_user, slug)
    title = kernel_slug.replace("-", " ").title()
    script_text = script_path.read_text(encoding="utf-8")

    kaggle_mcp.save_notebook(full_slug, title, script_text, token=token)

    deadline = time.monotonic() + timeout_sec
    last_status = "QUEUED"
    while True:
        status_resp = kaggle_mcp.session_status(user, kernel_slug, token=token)
        last_status = str(status_resp.get("status", "")).upper()
        if last_status in TERMINAL_KAGGLE_STATUSES:
            break
        if time.monotonic() >= deadline:
            return _write_probe(out_dir, _empty_probe("kaggle", "pending", full_slug))
        time.sleep(poll_sec)

    output_resp = kaggle_mcp.session_output(user, kernel_slug, token=token)
    log_text = output_resp.get("log") or ""
    if log_text:
        (out_dir / f"{kernel_slug}.log").write_text(log_text, encoding="utf-8")

    for file_entry in output_resp.get("files") or []:
        url = file_entry.get("url")
        file_name = file_entry.get("file_name") or file_entry.get("fileName")
        if url and file_name:
            kaggle_mcp.download(url, out_dir / Path(file_name).name)

    report_path = _find_report_json(out_dir)
    if report_path is not None:
        raw_report = json.loads(report_path.read_text(encoding="utf-8"))
        return _write_probe(out_dir, normalize_probe(raw_report, backend="kaggle", source=full_slug))

    status = _classify_log_error(log_text) if last_status != "COMPLETE" or log_text else "error"
    return _write_probe(out_dir, _empty_probe("kaggle", status, full_slug))


def run_probe(
    script_path: Path | str,
    backend: str,
    *,
    out_dir: Path | str,
    kaggle_user: str | None = None,
    slug: str | None = None,
    token: str | None = None,
    timeout_sec: int = 1800,
    poll_sec: int = 15,
) -> dict:
    """Run or export a workload probe using the selected backend and write workload_probe.json."""
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported probe backend {backend!r}. Expected one of {VALID_BACKENDS}.")
    script = Path(script_path)
    if not script.is_file():
        raise FileNotFoundError(f"Probe script not found: {script}")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if backend == "export_only":
        return _run_export_only(script, out_path)
    if backend == "local":
        return _run_local(script, out_path, timeout_sec=timeout_sec)
    return _run_kaggle(
        script,
        out_path,
        kaggle_user=kaggle_user,
        slug=slug,
        token=token,
        timeout_sec=timeout_sec,
        poll_sec=poll_sec,
    )


def _resolve_experiment(report: dict, probe: dict) -> dict:
    experiments = report.get("experiments") or []
    exp_id = probe.get("experiment_id")
    if exp_id:
        for exp in experiments:
            if exp.get("id") == exp_id:
                return exp
        raise ValueError(f"Experiment {exp_id!r} not found in report.")

    proposal_id = probe.get("proposal_id")
    if proposal_id:
        for contribution in report.get("contributions") or []:
            for proposal in contribution.get("proposals") or []:
                if proposal.get("id") == proposal_id:
                    target_exp_id = proposal.get("experiment_id")
                    for exp in experiments:
                        if exp.get("id") == target_exp_id:
                            return exp

    if len(experiments) == 1:
        return experiments[0]
    raise ValueError("Could not match probe to an experiment in the report (missing experiment_id/proposal_id).")


def _hardware_differs(target: dict, measured: dict | None) -> bool:
    if not measured:
        return False
    target_device = (target.get("device") or "").casefold()
    target_count = target.get("count")
    if target_count is not None and measured.get("gpu_count") is not None:
        if int(measured["gpu_count"]) != int(target_count):
            return True
    for gpu in measured.get("gpus") or []:
        name = (gpu.get("name") or "").casefold()
        if name and target_device and name not in target_device and target_device not in name:
            return True
    return False


def apply_probe_to_report(report: dict, probe: dict) -> dict:
    """Merge a normalized workload probe into an analysis report."""
    updated = copy.deepcopy(report)
    if "arms" in probe and "status" not in probe:
        probe = normalize_probe(probe)

    experiment = _resolve_experiment(updated, probe)
    target = probe.get("target_hardware") or _target_hw_dict()
    target_device = target.get("device") or TARGET_HARDWARE.device
    target_vram_gb = target.get("vram_gb_per_device")

    probe_status = probe.get("status")
    peak_mb = probe.get("peak_vram_mb_per_gpu")
    measured = probe.get("measured_hardware")

    if probe_status == "fits":
        fit_status = "fits"
    elif probe_status == "oom":
        fit_status = "does_not_fit"
    else:
        fit_status = "unknown"

    hw_label = target_device
    if measured and measured.get("gpus"):
        gpu_names = sorted({g.get("name") for g in measured["gpus"] if g.get("name")})
        if gpu_names:
            hw_label = f"{measured.get('gpu_count', len(measured['gpus']))}x {', '.join(gpu_names)}"

    if peak_mb is not None:
        peak_gb = peak_mb / 1024.0
        target_str = f" vs {target_vram_gb} GB target" if target_vram_gb is not None else ""
        bottleneck = (
            f"Measured pilot on {hw_label}: peak VRAM {peak_mb:.1f} MB/GPU ({peak_gb:.2f} GB){target_str}."
        )
    else:
        bottleneck = f"Measured pilot on {hw_label} ended with status '{probe_status}'."

    fits = experiment.setdefault("hardware_fit", [])
    existing_fit = next((f for f in fits if f.get("hardware", "").casefold() == target_device.casefold()), None)
    new_fit = {"hardware": target_device, "status": fit_status, "bottleneck": bottleneck}
    if existing_fit is not None:
        existing_fit.update(new_fit)
    else:
        fits.append(new_fit)

    est_minutes = probe.get("estimated_full_minutes")
    hours = round(float(est_minutes) / 60.0, 2) if est_minutes is not None else None
    basis_parts = [f"backend={probe.get('backend')}"]
    if probe.get("source"):
        basis_parts.append(f"source={probe['source']}")
    if est_minutes is not None:
        basis_parts.append(f"est_full={est_minutes} min")
    if probe.get("sec_per_step") is not None:
        basis_parts.append(f"sec_per_step={probe['sec_per_step']}")
    if peak_mb is not None:
        basis_parts.append(f"peak_vram={peak_mb} MB/GPU")
    new_runtime = {
        "hardware": target_device,
        "hours": hours,
        "confidence": "measured_pilot",
        "basis": "; ".join(basis_parts),
    }

    runtimes = experiment.setdefault("estimated_runtime", [])
    existing_rt = next((r for r in runtimes if r.get("hardware", "").casefold() == target_device.casefold()), None)
    if existing_rt is not None:
        existing_rt.update(new_runtime)
    else:
        runtimes.append(new_runtime)

    if _hardware_differs(target, measured):
        experiment["measured_hardware"] = measured

    return updated
