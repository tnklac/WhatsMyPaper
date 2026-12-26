"""Offline unit tests for nodes.probe_codegen_node and CLI --generate-probe."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from main import main
from nodes.probe_codegen_node import (
    GeneratedProbeScript,
    fetch_github_repo_context,
    generate_probe_script,
    parse_github_repo,
    repair_probe_script,
    select_probe_target,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPO_ROOT / "parsed_papers" / "nlp-peft-l_2xqliw" / "analysis-helium"


def _fake_http_response(body: str | bytes):
    resp = MagicMock()
    resp.read.return_value = body.encode("utf-8") if isinstance(body, str) else body
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


class TestParseGithubRepo(unittest.TestCase):
    def test_valid_and_invalid_urls(self):
        self.assertEqual(parse_github_repo("https://github.com/GraphPKU/PiSSA"), ("GraphPKU", "PiSSA"))
        self.assertEqual(parse_github_repo("github.com/rosa-paper/rosa"), ("rosa-paper", "rosa"))
        self.assertEqual(parse_github_repo("https://github.com/GraphPKU/PiSSA.git"), ("GraphPKU", "PiSSA"))
        self.assertEqual(parse_github_repo("github.com/rosa-paper/rosa.git/"), ("rosa-paper", "rosa"))
        self.assertIsNone(parse_github_repo("https://gitlab.com/user/repo"))
        self.assertIsNone(parse_github_repo("https://huggingface.co/datasets/glue"))
        self.assertIsNone(parse_github_repo("https://github.com/only-owner"))
        self.assertIsNone(parse_github_repo(""))


class TestSelectProbeTarget(unittest.TestCase):
    def test_saved_analysis_reports(self):
        pissa_report = json.loads((ANALYSIS_DIR / "01-W4415795259.json").read_text(encoding="utf-8"))
        pissa_target = select_probe_target(pissa_report)
        self.assertEqual(pissa_target["code_url"], "https://github.com/GraphPKU/PiSSA")
        self.assertEqual(pissa_target["experiment_id"], "experiment-2")
        self.assertIsNotNone(pissa_target["proposal"])

        rosa_report = json.loads((ANALYSIS_DIR / "05-W4400601262.json").read_text(encoding="utf-8"))
        rosa_target = select_probe_target(rosa_report)
        self.assertEqual(rosa_target["code_url"], "https://github.com/rosa-paper/rosa")
        self.assertEqual(rosa_target["experiment_id"], "experiment-4")
        self.assertIsNotNone(rosa_target["proposal"])

        pf2lora_report = json.loads((ANALYSIS_DIR / "04-W4416112007.json").read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            select_probe_target(pf2lora_report)


class TestFetchGithubRepoContext(unittest.TestCase):
    def test_selects_files_and_respects_max_chars_truncation(self):
        root_listing = [
            {"name": "README.md", "path": "README.md", "type": "file", "download_url": "https://raw.example/README.md"},
            {"name": "requirements.txt", "path": "requirements.txt", "type": "file", "download_url": "https://raw.example/requirements.txt"},
            {"name": "train_pissa.py", "path": "train_pissa.py", "type": "file", "download_url": "https://raw.example/train_pissa.py"},
            {"name": "notes.txt", "path": "notes.txt", "type": "file", "download_url": "https://raw.example/notes.txt"},
        ]
        url_map = {
            "https://api.github.com/repos/GraphPKU/PiSSA/contents": json.dumps(root_listing),
            "https://raw.example/README.md": "# PiSSA\n" + ("A" * 40),
            "https://raw.example/requirements.txt": "torch>=2.1.0\npeft\n",
            "https://raw.example/train_pissa.py": "print('train')\n" * 5,
        }

        def fake_urlopen(req, timeout=15.0, context=None):
            return _fake_http_response(url_map[req.full_url])

        with patch("nodes.probe_codegen_node.urlopen", side_effect=fake_urlopen):
            ctx = fetch_github_repo_context("https://github.com/GraphPKU/PiSSA", max_chars=55)

        self.assertEqual(ctx["owner"], "GraphPKU")
        self.assertEqual(ctx["repo"], "PiSSA")
        self.assertTrue(ctx["truncated"])
        self.assertIn("README.md", ctx["files"])
        self.assertIn("requirements.txt", ctx["files"])
        self.assertNotIn("notes.txt", ctx["files"])
        self.assertLessEqual(sum(len(v) for v in ctx["files"].values()), 55)

        with patch("nodes.probe_codegen_node.urlopen", side_effect=fake_urlopen):
            ctx_full = fetch_github_repo_context("https://github.com/GraphPKU/PiSSA", max_chars=10_000)

        self.assertFalse(ctx_full["truncated"])
        self.assertEqual(list(ctx_full["files"].keys()), ["README.md", "requirements.txt", "train_pissa.py"])


class TestGenerateAndRepairProbeScript(unittest.TestCase):
    def _mock_model_returning(self, generated: GeneratedProbeScript):
        structured = MagicMock()
        structured.invoke.return_value = generated
        model_instance = MagicMock()
        model_instance.with_structured_output.return_value = structured
        return model_instance

    def test_generate_probe_script_valid_and_syntax_error(self):
        rosa_report = json.loads((ANALYSIS_DIR / "05-W4400601262.json").read_text(encoding="utf-8"))
        repo_ctx = {"repo_url": "https://github.com/rosa-paper/rosa", "owner": "rosa-paper", "repo": "rosa", "files": {}, "truncated": False}

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "probe_rosa.py"
            valid_resp = GeneratedProbeScript(
                script="import argparse\nprint('ok')\n",
                assumptions=["T4 fp16"],
                upstream_risks=["none"],
            )
            with patch("nodes.probe_codegen_node.load_dotenv"):
                with patch("nodes.probe_codegen_node.ChatGoogleGenerativeAI", return_value=self._mock_model_returning(valid_resp)):
                    res = generate_probe_script(rosa_report, out_path=out_file, repo_context=repo_ctx)

            self.assertTrue(out_file.exists())
            self.assertEqual(out_file.read_text(encoding="utf-8"), "import argparse\nprint('ok')\n")
            self.assertEqual(res["paper_id"], "https://openalex.org/W4400601262")
            self.assertEqual(res["code_url"], "https://github.com/rosa-paper/rosa")
            self.assertEqual(res["assumptions"], ["T4 fp16"])

            bad_file = Path(tmp) / "broken_probe.py"
            bad_resp = GeneratedProbeScript(
                script="def broken(:\n    pass\n",
                assumptions=[],
                upstream_risks=[],
            )
            with patch("nodes.probe_codegen_node.load_dotenv"):
                with patch("nodes.probe_codegen_node.ChatGoogleGenerativeAI", return_value=self._mock_model_returning(bad_resp)):
                    with self.assertRaises(ValueError):
                        generate_probe_script(rosa_report, out_path=bad_file, repo_context=repo_ctx)
            self.assertFalse(bad_file.exists())

    def test_repair_probe_script_writes_compilable_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_file = Path(tmp) / "probe.py"
            script_file.write_text("import nonexistent_broken_call\nx = 1 / 0\n", encoding="utf-8")

            fixed_resp = GeneratedProbeScript(
                script="x = 1\nprint(x)\n",
                assumptions=["fixed division"],
                upstream_risks=[],
            )
            with patch("nodes.probe_codegen_node.load_dotenv"):
                with patch("nodes.probe_codegen_node.ChatGoogleGenerativeAI", return_value=self._mock_model_returning(fixed_resp)):
                    res = repair_probe_script(script_file, "ZeroDivisionError: division by zero")

            self.assertEqual(res["script_path"], str(script_file))
            repaired_src = script_file.read_text(encoding="utf-8")
            compile(repaired_src, str(script_file), "exec")
            self.assertEqual(repaired_src, "x = 1\nprint(x)\n")

    def test_generate_probe_script_system_prompt_includes_kaggle_guards(self):
        rosa_report = json.loads((ANALYSIS_DIR / "05-W4400601262.json").read_text(encoding="utf-8"))
        repo_ctx = {"repo_url": "https://github.com/rosa-paper/rosa", "owner": "rosa-paper", "repo": "rosa", "files": {}, "truncated": False}
        valid_resp = GeneratedProbeScript(
            script="import argparse\nprint('ok')\n",
            assumptions=[],
            upstream_risks=[],
        )
        model_instance = self._mock_model_returning(valid_resp)

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "probe_rosa.py"
            with patch("nodes.probe_codegen_node.load_dotenv"):
                with patch("nodes.probe_codegen_node.ChatGoogleGenerativeAI", return_value=model_instance):
                    generate_probe_script(rosa_report, out_path=out_file, repo_context=repo_ctx)

        messages = model_instance.with_structured_output.return_value.invoke.call_args.args[0]
        system_role, system_prompt = messages[0]
        self.assertEqual(system_role, "system")
        self.assertIn("is_torchao_available", system_prompt)
        self.assertIn("GradScaler", system_prompt)
        self.assertIn("torch.float32", system_prompt)
        self.assertIn("model.float()", system_prompt)


class TestGenerateProbeCLI(unittest.TestCase):
    def test_cli_generate_probe_outputs_json(self):
        report_path = ANALYSIS_DIR / "05-W4400601262.json"
        expected = {
            "script_path": "probe_output/probe_05-W4400601262.py",
            "paper_id": "https://openalex.org/W4400601262",
            "experiment_id": "experiment-4",
            "code_url": "https://github.com/rosa-paper/rosa",
            "assumptions": ["fp16"],
            "upstream_risks": [],
        }
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "main.py",
                "--generate-probe",
                str(report_path),
                "--probe-out",
                tmp,
                "--probe-epochs",
                "1",
                "--probe-max-steps",
                "10",
            ]
            with patch.object(sys, "argv", argv):
                with patch("nodes.probe_codegen_node.generate_probe_script", return_value=expected) as mock_gen:
                    with redirect_stdout(buf):
                        main()
        mock_gen.assert_called_once()
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed, expected)


if __name__ == "__main__":
    unittest.main()
