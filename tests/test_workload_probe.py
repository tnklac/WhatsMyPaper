"""Offline unit tests for tools.kaggle_mcp, nodes.workload_probe_node, and CLI probe flags."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from main import main
from nodes.reproduction_plan_node import reproduction_plan, rerank_plans
from nodes.workload_probe_node import (
    apply_probe_to_report,
    build_batch_runner_script,
    normalize_batch_probe,
    normalize_probe,
    run_batch_probe,
    run_probe,
)
from tools import kaggle_mcp


def _fake_http_response(body: str | bytes):
    resp = MagicMock()
    resp.read.return_value = body.encode("utf-8") if isinstance(body, str) else body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


class TestKaggleMCP(unittest.TestCase):
    def test_resolve_token_order_and_missing(self):
        with patch("tools.kaggle_mcp.load_dotenv"):
            with patch.dict("os.environ", {"KAGGLE_API_TOKEN": "tok_env", "KAGGLE_API_KEY": "key_env"}, clear=True):
                self.assertEqual(kaggle_mcp.resolve_token("explicit_tok"), "explicit_tok")
                self.assertEqual(kaggle_mcp.resolve_token(), "tok_env")
            with patch.dict("os.environ", {"KAGGLE_API_KEY": "key_env"}, clear=True):
                self.assertEqual(kaggle_mcp.resolve_token(), "key_env")
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaises(kaggle_mcp.KaggleMCPError):
                    kaggle_mcp.resolve_token()

    def test_call_tool_parses_sse_and_handles_is_error(self):
        sse_ok = 'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"{\\"status\\": \\"COMPLETE\\"}"}],"isError":false}}\n\n'
        with patch("tools.kaggle_mcp.resolve_token", return_value="KGAT_secret"):
            with patch("tools.kaggle_mcp.urlopen", return_value=_fake_http_response(sse_ok)) as mock_open:
                res = kaggle_mcp.session_status("user1", "slug1")
        self.assertEqual(res, {"status": "COMPLETE"})
        req = mock_open.call_args.args[0]
        self.assertEqual(req.get_header("Authorization"), "Bearer KGAT_secret")

        sse_err = 'data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"bad slug"}],"isError":true}}\n'
        with patch("tools.kaggle_mcp.resolve_token", return_value="KGAT_secret"):
            with patch("tools.kaggle_mcp.urlopen", return_value=_fake_http_response(sse_err)):
                with self.assertRaises(kaggle_mcp.KaggleMCPError) as ctx:
                    kaggle_mcp.session_status("user1", "bad")
        self.assertNotIn("KGAT_secret", str(ctx.exception))
        self.assertIn("bad slug", str(ctx.exception))

    def test_download_writes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "sub" / "out.json"
            with patch("tools.kaggle_mcp.urlopen", return_value=_fake_http_response(b'{"ok": true}')):
                out = kaggle_mcp.download("https://storage.example/signed", dest)
            self.assertEqual(out, dest)
            self.assertEqual(dest.read_text(encoding="utf-8"), '{"ok": true}')

    def test_save_notebook_request_fields(self):
        sse_ok = 'data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"{\\"id\\": 42}"}],"isError":false}}\n'
        with patch("tools.kaggle_mcp.resolve_token", return_value="KGAT_secret"):
            with patch("tools.kaggle_mcp.urlopen", return_value=_fake_http_response(sse_ok)) as mock_open:
                res = kaggle_mcp.save_notebook("u/slug", "Title", "print(1)")
        self.assertEqual(res, {"id": 42})
        req = mock_open.call_args.args[0]
        sent = json.loads(req.data.decode("utf-8"))
        self.assertEqual(sent["params"]["name"], "save_notebook")
        nb_req = sent["params"]["arguments"]["request"]
        self.assertIs(nb_req["enableGpuNullable"], True)
        self.assertIs(nb_req["enableInternetNullable"], True)
        self.assertEqual(nb_req["machineShapeNullable"], "NvidiaTeslaT4")

    def test_session_status_and_output_version_label(self):
        with patch("tools.kaggle_mcp.call_tool", return_value={}) as m_call:
            kaggle_mcp.session_status("u1", "s1")
            kaggle_mcp.session_status("u1", "s1", version_label="3")
            kaggle_mcp.session_output("u1", "s1")
            kaggle_mcp.session_output("u1", "s1", version_label="3")

        self.assertEqual(
            m_call.call_args_list[0].args[:2],
            ("get_notebook_session_status", {"userName": "u1", "kernelSlug": "s1"}),
        )
        self.assertEqual(
            m_call.call_args_list[1].args[:2],
            ("get_notebook_session_status", {"userName": "u1", "kernelSlug": "s1", "versionLabelNullable": "3"}),
        )
        self.assertEqual(
            m_call.call_args_list[2].args[:2],
            ("list_notebook_session_output", {"userName": "u1", "kernelSlug": "s1"}),
        )
        self.assertEqual(
            m_call.call_args_list[3].args[:2],
            ("list_notebook_session_output", {"userName": "u1", "kernelSlug": "s1", "versionLabelNullable": "3"}),
        )


class TestWorkloadProbeNode(unittest.TestCase):
    def _sample_raw_report(self, *, status="ok", peak_smi=3855, gpu_name="Tesla T4", gpu_count=2):
        return {
            "paper_id": "https://openalex.org/W4400601262",
            "proposal_id": "contribution-4-proposal-1",
            "environment": {
                "gpu_count": gpu_count,
                "gpus": [{"index": i, "name": gpu_name, "total_vram_mb": 14911.7} for i in range(gpu_count)],
            },
            "settings_provenance": {"pilot_chosen": {"batch_size": 32}},
            "arms": [
                {
                    "arm": "lora",
                    "status": status,
                    "mean_sec_per_step": 0.4894,
                    "estimated_10_epoch_minutes": 22.32,
                    "peak_vram_allocated_mb_per_gpu": {"cuda:0": 3261.0},
                    "nvidia_smi_peak_mb_per_gpu": {"cuda:0": {"name": gpu_name, "peak_used_mb": peak_smi}},
                },
                {
                    "arm": "rosa",
                    "status": status,
                    "mean_sec_per_step": 0.4991,
                    "estimated_10_epoch_minutes": 22.56,
                    "peak_vram_allocated_mb_per_gpu": {"cuda:0": 3268.3},
                    "nvidia_smi_peak_mb_per_gpu": {"cuda:0": {"name": gpu_name, "peak_used_mb": peak_smi}},
                },
            ],
        }

    def test_normalize_probe_fits_and_oom(self):
        fits = normalize_probe(self._sample_raw_report(), backend="kaggle", source="u/s")
        self.assertEqual(fits["status"], "fits")
        self.assertEqual(fits["peak_vram_mb_per_gpu"], 3855.0)
        self.assertEqual(fits["sec_per_step"], 0.4991)
        self.assertEqual(fits["estimated_full_minutes"], 22.56)
        self.assertEqual(fits["measured_hardware"]["gpu_count"], 2)

        oom = normalize_probe(self._sample_raw_report(status="oom", peak_smi=16500), backend="local")
        self.assertEqual(oom["status"], "oom")

    def test_normalize_probe_on_actual_rosa_pilot_report(self):
        report_path = Path(__file__).resolve().parents[1] / "experiments" / "rosa_pilot" / "kaggle_output_v3" / "rosa_pilot_report.json"
        raw = json.loads(report_path.read_text(encoding="utf-8"))
        probe = normalize_probe(raw, backend="kaggle", source="cymeu4l0t/rosa-vs-lora-cola-t4x2-pilot")
        self.assertEqual(probe["status"], "fits")
        self.assertAlmostEqual(probe["peak_vram_mb_per_gpu"], 3855.0, places=1)
        self.assertEqual(probe["measured_hardware"]["gpu_count"], 2)

    def test_normalize_probe_on_actual_pissa_pilot_report_list_vram(self):
        report_path = Path(__file__).resolve().parents[1] / "experiments" / "pissa_pilot" / "kaggle_output_v3" / "probe_report.json"
        raw = json.loads(report_path.read_text(encoding="utf-8"))
        probe = normalize_probe(raw, backend="kaggle", source="cymeu4l0t/pissa-deberta-rte-t4x2-probe")
        self.assertEqual(probe["status"], "fits")
        self.assertIsNotNone(probe["peak_vram_mb_per_gpu"])
        self.assertAlmostEqual(probe["peak_vram_mb_per_gpu"], 10265.0, places=1)

    def test_normalize_probe_skips_zero_nvidia_smi_and_batch_4papers(self):
        raw_zero_smi = {
            "environment": {"gpu_count": 1, "gpus": [{"name": "Tesla T4", "total_vram_mb": 14911.69}]},
            "arms": [{
                "name": "arm0",
                "status": "ok",
                "nvidia_smi_peak_mb_per_gpu": [0.0],
                "peak_vram_reserved_mb_per_gpu": [4321.5],
                "peak_vram_allocated_mb_per_gpu": [3210.0],
            }],
        }
        probe = normalize_probe(raw_zero_smi, backend="kaggle")
        self.assertAlmostEqual(probe["peak_vram_mb_per_gpu"], 4321.5, places=1)

        batch_path = Path(__file__).resolve().parents[1] / "experiments" / "batch_4papers" / "kaggle_output" / "batch_probe_report.json"
        batch_raw = json.loads(batch_path.read_text(encoding="utf-8"))
        expected = {
            "01_pissa_probe.py": 10122.0,
            "02_rosa_probe.py": 5976.0,
            "03_qlora_mt_probe.py": 6784.0,
            "04_pf2lora_probe.py": 2058.0,
        }
        for job in batch_raw["jobs"]:
            norm = normalize_probe(job["raw_report"], backend="kaggle")
            self.assertAlmostEqual(norm["peak_vram_mb_per_gpu"], expected[job["script"]], places=1)

    def test_run_probe_export_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script = tmp_dir / "pilot.py"
            script.write_text("print('hi')\n", encoding="utf-8")
            out_dir = tmp_dir / "out"
            probe = run_probe(script, "export_only", out_dir=out_dir)
            self.assertEqual(probe["status"], "exported")
            self.assertTrue((out_dir / "pilot.py").is_file())
            self.assertTrue((out_dir / "README_RUN.md").is_file())
            self.assertTrue((out_dir / "workload_probe.json").is_file())

    def test_run_probe_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script = tmp_dir / "pilot.py"
            script.write_text("pass\n", encoding="utf-8")
            out_dir = tmp_dir / "out"
            raw = self._sample_raw_report()

            def fake_run(cmd, capture_output, text, timeout):
                Path(cmd[cmd.index("--output-dir") + 1], "rosa_pilot_report.json").write_text(
                    json.dumps(raw), encoding="utf-8"
                )
                return MagicMock(returncode=0, stdout="ok\n", stderr="")

            with patch("nodes.workload_probe_node.subprocess.run", side_effect=fake_run):
                probe = run_probe(script, "local", out_dir=out_dir)
            self.assertEqual(probe["status"], "fits")
            self.assertEqual(probe["backend"], "local")
            self.assertTrue((out_dir / "workload_probe.json").is_file())

    def test_run_probe_local_with_real_dummy_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script = tmp_dir / "dummy_pilot.py"
            script.write_text(
                "import argparse, json\n"
                "from pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--output-dir', required=True)\n"
                "args = p.parse_args()\n"
                "Path(args.output_dir, 'dummy_report.json').write_text(json.dumps({\n"
                "    'paper_id': 'W1', 'experiment_id': 'exp-1',\n"
                "    'arms': [{'arm': 'a', 'status': 'ok', 'mean_sec_per_step': 0.25,\n"
                "              'estimated_10_epoch_minutes': 5.0,\n"
                "              'nvidia_smi_peak_mb_per_gpu': {'cuda:0': {'peak_used_mb': 1024}}}]\n"
                "}))\n",
                encoding="utf-8",
            )
            out_dir = tmp_dir / "out"
            probe = run_probe(script, "local", out_dir=out_dir)
            self.assertEqual(probe["status"], "fits")
            self.assertEqual(probe["backend"], "local")
            self.assertEqual(probe["peak_vram_mb_per_gpu"], 1024.0)
            self.assertTrue((out_dir / "workload_probe.json").is_file())

    def test_run_probe_kaggle_polls_and_downloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script = tmp_dir / "run_rosa_pilot.py"
            script.write_text("print('pilot')\n", encoding="utf-8")
            out_dir = tmp_dir / "k_out"
            raw = self._sample_raw_report()

            def fake_download(url, dest):
                Path(dest).write_text(json.dumps(raw), encoding="utf-8")
                return Path(dest)

            with patch("tools.kaggle_mcp.save_notebook", return_value={"id": 1}) as m_save, \
                 patch("tools.kaggle_mcp.session_status", side_effect=[{"status": "RUNNING"}, {"status": "COMPLETE"}]), \
                 patch("tools.kaggle_mcp.session_output", return_value={
                     "log": '{"stream_name":"stdout","data":"done"}\n',
                     "files": [{"url": "https://signed/r.json", "file_name": "rosa_pilot_report.json"}],
                 }), \
                 patch("tools.kaggle_mcp.download", side_effect=fake_download), \
                 patch("nodes.workload_probe_node.time.sleep"):
                probe = run_probe(script, "kaggle", out_dir=out_dir, kaggle_user="u1", slug="s1", poll_sec=1)

            m_save.assert_called_once()
            self.assertEqual(probe["status"], "fits")
            self.assertEqual(probe["source"], "u1/s1")
            self.assertTrue((out_dir / "s1.log").is_file())
            self.assertTrue((out_dir / "workload_probe.json").is_file())

    def test_run_probe_kaggle_pins_ref_and_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script = tmp_dir / "run_probe.py"
            script.write_text("print('pilot')\n", encoding="utf-8")
            out_dir = tmp_dir / "k_out"
            raw = self._sample_raw_report()

            def fake_download(url, dest):
                Path(dest).write_text(json.dumps(raw), encoding="utf-8")
                return Path(dest)

            with patch("tools.kaggle_mcp.save_notebook", return_value={"ref": "/code/cymeu4l0t/actual-slug", "version_number": 2}), \
                 patch("tools.kaggle_mcp.session_status", return_value={"status": "COMPLETE"}) as m_status, \
                 patch("tools.kaggle_mcp.session_output", return_value={
                     "log": "",
                     "files": [{"url": "https://signed/r.json", "file_name": "probe_report.json"}],
                 }) as m_output, \
                 patch("tools.kaggle_mcp.download", side_effect=fake_download):
                probe = run_probe(script, "kaggle", out_dir=out_dir, kaggle_user="u1", slug="requested-slug", poll_sec=1)

            m_status.assert_called_once_with("cymeu4l0t", "actual-slug", version_label=None, token=None)
            m_output.assert_called_once_with("cymeu4l0t", "actual-slug", version_label=None, token=None)
            self.assertEqual(probe["source"], "cymeu4l0t/actual-slug")
            self.assertEqual(probe["status"], "fits")

    def test_run_probe_kaggle_ignores_stale_report_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script = tmp_dir / "run_probe.py"
            script.write_text("print('pilot')\n", encoding="utf-8")
            out_dir = tmp_dir / "k_out"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "probe_report.json").write_text(json.dumps(self._sample_raw_report()), encoding="utf-8")

            with patch("tools.kaggle_mcp.save_notebook", return_value={"ref": "/code/u1/s1", "version_number": 5}), \
                 patch("tools.kaggle_mcp.session_status", return_value={"status": "ERROR"}), \
                 patch("tools.kaggle_mcp.session_output", return_value={
                     "log": "ModuleNotFoundError: No module named 'missing_pkg'",
                     "files": [],
                 }):
                probe = run_probe(script, "kaggle", out_dir=out_dir, kaggle_user="u1", slug="s1", poll_sec=1)

            self.assertEqual(probe["status"], "env_error")

    def test_apply_probe_to_report_and_rerank(self):
        report_a = {
            "paper_id": "W4400601262",
            "title": "ROSA",
            "experiments": [{
                "id": "experiment-4",
                "experiment": "ROSA vs LoRA",
                "importance": "main",
                "required_runs": ["rosa", "lora"],
                "reproduction_scope": {"original_setup": "x", "reduced_setup": None, "claim_retained": None},
                "hardware_fit": [{"hardware": "NVIDIA T4", "status": "unknown", "bottleneck": "Not documented"}],
                "estimated_runtime": [{"hardware": "NVIDIA T4", "hours": None, "confidence": "unknown", "basis": "None"}],
                "artifacts": [{"kind": "code", "location": "https://github.com/rosa-paper/rosa", "access_verified": True}],
                "missing_information": [],
            }],
            "contributions": [{
                "id": "contribution-4",
                "claim": "ROSA beats LoRA",
                "sources": ["Table 2"],
                "evidence": [{"kind": "table", "source": "Table 2", "scope": "CoLA", "experiment_ids": ["experiment-4"]}],
                "proposals": [{"id": "contribution-4-proposal-1", "experiment_id": "experiment-4"}],
            }],
        }
        report_b = {
            "paper_id": "W_other",
            "title": "Other",
            "experiments": [{
                "id": "experiment-1",
                "experiment": "Other exp",
                "importance": "main",
                "required_runs": ["r1"],
                "reproduction_scope": {"original_setup": "y", "reduced_setup": None, "claim_retained": None},
                "hardware_fit": [{"hardware": "NVIDIA T4", "status": "likely_fits", "bottleneck": "ok"}],
                "estimated_runtime": [],
                "artifacts": [{"kind": "code", "location": "https://github.com/o/r", "access_verified": True}],
                "missing_information": [],
            }],
            "contributions": [{
                "id": "c1",
                "claim": "Other claim",
                "sources": ["Table 1"],
                "evidence": [{"kind": "table", "source": "Table 1", "scope": "all", "experiment_ids": ["experiment-1"]}],
            }],
        }
        probe = normalize_probe(
            self._sample_raw_report(gpu_name="NVIDIA A100", gpu_count=1),
            backend="kaggle",
            source="u1/s1",
        )
        updated_a = apply_probe_to_report(report_a, probe)
        exp = updated_a["experiments"][0]
        self.assertEqual(exp["hardware_fit"][0]["status"], "fits")
        self.assertIn("3855.0 MB/GPU", exp["hardware_fit"][0]["bottleneck"])
        self.assertEqual(exp["estimated_runtime"][0]["confidence"], "measured_pilot")
        self.assertEqual(exp["estimated_runtime"][0]["hours"], 0.38)
        self.assertIn("measured_hardware", exp)

        ranked = rerank_plans([reproduction_plan(report_b), reproduction_plan(updated_a)])
        self.assertEqual(ranked[0]["paper_id"], "W4400601262")
        self.assertEqual(ranked[0]["best_hardware_fit"], "fits")

        oom_probe = normalize_probe(self._sample_raw_report(status="oom", peak_smi=16500), backend="local")
        updated_oom = apply_probe_to_report(report_a, oom_probe)
        self.assertEqual(updated_oom["experiments"][0]["hardware_fit"][0]["status"], "does_not_fit")
        self.assertEqual(updated_oom["experiments"][0]["estimated_runtime"][0]["confidence"], "measured_pilot")


class TestMainProbeCLI(unittest.TestCase):
    def test_cli_probe_export_only_and_import_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            script = tmp_dir / "pilot.py"
            script.write_text("print('ok')\n", encoding="utf-8")
            out_dir = tmp_dir / "out"

            with patch.object(sys, "argv", ["main.py", "--probe", str(script), "--probe-out", str(out_dir)]):
                main()
            self.assertTrue((out_dir / "workload_probe.json").is_file())

            report_path = tmp_dir / "report.json"
            report_path.write_text(json.dumps({
                "paper_id": "W1",
                "experiments": [{"id": "exp-1", "hardware_fit": [], "estimated_runtime": []}],
            }), encoding="utf-8")
            probe_path = tmp_dir / "probe.json"
            probe_path.write_text(json.dumps({
                "backend": "local",
                "experiment_id": "exp-1",
                "status": "fits",
                "peak_vram_mb_per_gpu": 2048.0,
                "estimated_full_minutes": 12.0,
            }), encoding="utf-8")

            with patch.object(sys, "argv", ["main.py", "--import-probe", str(probe_path), "--into", str(report_path)]):
                main()
            updated = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(updated["experiments"][0]["hardware_fit"][0]["status"], "fits")
            self.assertEqual(updated["experiments"][0]["estimated_runtime"][0]["confidence"], "measured_pilot")


class TestBatchWorkloadProbe(unittest.TestCase):
    def _write_dummy_ok_script(self, path: Path, *, exp_id: str = "exp-ok") -> Path:
        path.write_text(
            "import argparse, json\n"
            "from pathlib import Path\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--output-dir', required=True)\n"
            "args = p.parse_args()\n"
            f"Path(args.output_dir, '{path.stem}_report.json').write_text(json.dumps({{\n"
            "    'paper_id': 'W1',\n"
            f"    'experiment_id': {exp_id!r},\n"
            "    'arms': [{'arm': 'a', 'status': 'ok', 'mean_sec_per_step': 0.25,\n"
            "              'estimated_10_epoch_minutes': 5.0,\n"
            "              'nvidia_smi_peak_mb_per_gpu': {'cuda:0': {'peak_used_mb': 1024}}}]\n"
            "}), encoding='utf-8')\n",
            encoding="utf-8",
        )
        return path

    def _write_dummy_fail_script(self, path: Path) -> Path:
        path.write_text(
            "import sys\n"
            "sys.stderr.write('intentional failure\\n')\n"
            "sys.exit(2)\n",
            encoding="utf-8",
        )
        return path

    def test_build_batch_runner_script_compiles_and_embeds_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s1 = self._write_dummy_ok_script(tmp_dir / "one.py")
            s2 = self._write_dummy_fail_script(tmp_dir / "two.py")

            for parallel in (False, True):
                src = build_batch_runner_script([s1, s2], parallel_single_gpu=parallel, per_job_timeout_sec=120)
                compile(src, "run_batch_probe.py", "exec")
                self.assertIn("one.py", src)
                self.assertIn("two.py", src)
                self.assertIn(f"PARALLEL_SINGLE_GPU = {parallel!r}", src)
                self.assertIn("PER_JOB_TIMEOUT_SEC = 120", src)

    def test_run_batch_probe_local_isolates_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ok_script = self._write_dummy_ok_script(tmp_dir / "good.py", exp_id="exp-good")
            bad_script = self._write_dummy_fail_script(tmp_dir / "bad.py")
            out_dir = tmp_dir / "batch_out"

            res = run_batch_probe([ok_script, bad_script], "local", out_dir=out_dir)
            self.assertEqual(res["backend"], "local")
            self.assertTrue(res["batch"])
            self.assertEqual(len(res["results"]), 2)

            by_script = {r["script"]: r for r in res["results"]}
            self.assertEqual(by_script["good.py"]["status"], "fits")
            self.assertEqual(by_script["good.py"]["experiment_id"], "exp-good")
            self.assertEqual(by_script["good.py"]["peak_vram_mb_per_gpu"], 1024.0)

            self.assertEqual(by_script["bad.py"]["status"], "error")
            self.assertIn("intentional failure", by_script["bad.py"].get("error", ""))

            self.assertTrue((out_dir / "run_batch_probe.py").is_file())
            self.assertTrue((out_dir / "batch_probe_report.json").is_file())
            self.assertTrue((out_dir / "local_batch_probe.log").is_file())

    def test_run_batch_probe_local_classifies_import_error_as_env_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            env_err_script = tmp_dir / "missing_dep.py"
            env_err_script.write_text("raise ImportError('No module named foo')\n", encoding="utf-8")
            out_dir = tmp_dir / "batch_env_err"

            res = run_batch_probe([env_err_script], "local", out_dir=out_dir)
            self.assertEqual(len(res["results"]), 1)
            self.assertEqual(res["results"][0]["status"], "env_error")
            self.assertIn("No module named foo", res["results"][0].get("error", ""))

    def test_run_batch_probe_export_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s1 = self._write_dummy_ok_script(tmp_dir / "a.py")
            s2 = self._write_dummy_ok_script(tmp_dir / "b.py")
            out_dir = tmp_dir / "export_out"

            res = run_batch_probe([s1, s2], "export_only", out_dir=out_dir, parallel_single_gpu=True)
            self.assertEqual(res["backend"], "export_only")
            self.assertTrue(res["batch"])
            self.assertEqual(res["status"], "exported")
            self.assertEqual(res["scripts"], ["a.py", "b.py"])

            self.assertTrue((out_dir / "run_batch_probe.py").is_file())
            self.assertTrue((out_dir / "README_RUN.md").is_file())
            report_path = out_dir / "batch_probe_report.json"
            self.assertTrue(report_path.is_file())
            saved = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "exported")
            compile((out_dir / "run_batch_probe.py").read_text(encoding="utf-8"), "run_batch_probe.py", "exec")

    def test_run_batch_probe_kaggle_mocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s1 = self._write_dummy_ok_script(tmp_dir / "s1.py", exp_id="exp-1")
            s2 = self._write_dummy_fail_script(tmp_dir / "s2.py")
            out_dir = tmp_dir / "kaggle_out"

            raw_batch = {
                "jobs": [
                    {
                        "job_id": "job_0_s1",
                        "script": "s1.py",
                        "status": "ok",
                        "raw_report": {
                            "paper_id": "W1",
                            "experiment_id": "exp-1",
                            "arms": [{
                                "arm": "a",
                                "status": "ok",
                                "mean_sec_per_step": 0.5,
                                "estimated_10_epoch_minutes": 10.0,
                                "nvidia_smi_peak_mb_per_gpu": {"cuda:0": {"peak_used_mb": 2048}},
                            }],
                        },
                    },
                    {
                        "job_id": "job_1_s2",
                        "script": "s2.py",
                        "status": "error",
                        "raw_report": None,
                        "error": "boom",
                    },
                ]
            }

            def fake_download(url, dest):
                Path(dest).write_text(json.dumps(raw_batch), encoding="utf-8")
                return Path(dest)

            with patch("tools.kaggle_mcp.save_notebook", wraps=kaggle_mcp.save_notebook) as m_save, \
                 patch("tools.kaggle_mcp.call_tool", return_value={"id": 99}) as m_call, \
                 patch("tools.kaggle_mcp.session_status", side_effect=[{"status": "RUNNING"}, {"status": "COMPLETE"}]), \
                 patch("tools.kaggle_mcp.session_output", return_value={
                     "log": '{"stream_name":"stdout","data":"batch done"}\n',
                     "files": [{"url": "https://signed/batch_probe_report.json", "file_name": "batch_probe_report.json"}],
                 }), \
                 patch("tools.kaggle_mcp.download", side_effect=fake_download), \
                 patch("nodes.workload_probe_node.time.sleep"):
                res = run_batch_probe(
                    [s1, s2],
                    "kaggle",
                    out_dir=out_dir,
                    kaggle_user="u1",
                    slug="batch-slug",
                    poll_sec=1,
                )

            m_save.assert_called_once()
            m_call.assert_called_once()
            tool_name, req_payload = m_call.call_args.args[:2]
            self.assertEqual(tool_name, "save_notebook")
            self.assertEqual(req_payload["machineShapeNullable"], "NvidiaTeslaT4")
            self.assertIs(req_payload["enableGpuNullable"], True)
            self.assertIs(req_payload["enableInternetNullable"], True)

            self.assertEqual(res["backend"], "kaggle")
            self.assertTrue(res["batch"])
            self.assertEqual(res["source"], "u1/batch-slug")
            self.assertEqual(len(res["results"]), 2)
            self.assertEqual(res["results"][0]["status"], "fits")
            self.assertEqual(res["results"][1]["status"], "error")
            self.assertTrue((out_dir / "batch-slug.log").is_file())

    def test_run_batch_probe_kaggle_pins_ref_and_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s1 = self._write_dummy_ok_script(tmp_dir / "s1.py", exp_id="exp-1")
            out_dir = tmp_dir / "kaggle_out"
            raw_batch = {
                "jobs": [{
                    "job_id": "job_0_s1",
                    "script": "s1.py",
                    "status": "ok",
                    "raw_report": {
                        "paper_id": "W1",
                        "experiment_id": "exp-1",
                        "arms": [{
                            "arm": "a",
                            "status": "ok",
                            "mean_sec_per_step": 0.5,
                            "estimated_10_epoch_minutes": 10.0,
                            "nvidia_smi_peak_mb_per_gpu": {"cuda:0": {"peak_used_mb": 2048}},
                        }],
                    },
                }]
            }

            def fake_download(url, dest):
                Path(dest).write_text(json.dumps(raw_batch), encoding="utf-8")
                return Path(dest)

            with patch("tools.kaggle_mcp.save_notebook", return_value={"ref": "/code/cymeu4l0t/actual-batch-slug", "version_number": 4, "versionLabel": "v4-custom"}), \
                 patch("tools.kaggle_mcp.session_status", return_value={"status": "COMPLETE"}) as m_status, \
                 patch("tools.kaggle_mcp.session_output", return_value={
                     "log": "batch done\n",
                     "files": [{"url": "https://signed/batch_probe_report.json", "file_name": "batch_probe_report.json"}],
                 }) as m_output, \
                 patch("tools.kaggle_mcp.download", side_effect=fake_download):
                res = run_batch_probe(
                    [s1],
                    "kaggle",
                    out_dir=out_dir,
                    kaggle_user="u1",
                    slug="requested-batch",
                    poll_sec=1,
                )

            m_status.assert_called_once_with("cymeu4l0t", "actual-batch-slug", version_label="v4-custom", token=None)
            m_output.assert_called_once_with("cymeu4l0t", "actual-batch-slug", version_label="v4-custom", token=None)
            self.assertEqual(res["source"], "cymeu4l0t/actual-batch-slug")
            self.assertEqual(res["results"][0]["status"], "fits")

    def test_run_batch_probe_edge_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with self.assertRaises(ValueError):
                run_batch_probe([], "export_only", out_dir=tmp_dir / "out")
            with self.assertRaises(FileNotFoundError):
                run_batch_probe([tmp_dir / "does_not_exist.py"], "export_only", out_dir=tmp_dir / "out")

    def test_cli_probe_batch_export_only_and_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s1 = self._write_dummy_ok_script(tmp_dir / "p1.py", exp_id="exp-1")
            s2 = self._write_dummy_fail_script(tmp_dir / "p2.py")

            export_dir = tmp_dir / "cli_export"
            with patch.object(
                sys,
                "argv",
                [
                    "main.py",
                    "--probe-batch", str(s1), str(s2),
                    "--probe-backend", "export_only",
                    "--probe-out", str(export_dir),
                    "--parallel-single-gpu",
                ],
            ):
                main()
            self.assertTrue((export_dir / "run_batch_probe.py").is_file())
            self.assertTrue((export_dir / "README_RUN.md").is_file())
            exported = json.loads((export_dir / "batch_probe_report.json").read_text(encoding="utf-8"))
            self.assertEqual(exported["status"], "exported")

            local_dir = tmp_dir / "cli_local"
            with patch.object(
                sys,
                "argv",
                [
                    "main.py",
                    "--probe-batch", str(s1), str(s2),
                    "--probe-backend", "local",
                    "--probe-out", str(local_dir),
                ],
            ):
                main()
            raw_local = json.loads((local_dir / "batch_probe_report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(raw_local["jobs"]), 2)
            statuses = {j["script"]: j["status"] for j in raw_local["jobs"]}
            self.assertEqual(statuses["p1.py"], "ok")
            self.assertEqual(statuses["p2.py"], "error")
