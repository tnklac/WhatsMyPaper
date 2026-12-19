"""Offline tests for flexible hardware fit, artifact checks, resume, and reranking."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from nodes.analysis_node import analyze_manifest, assess_hardware_fit, verify_artifact_access
from nodes.paper_search_node import TARGET_HARDWARE
from nodes.reproduction_plan_node import reproduction_plan, rerank_plans


class TestAnalysisHelpers(unittest.TestCase):
    def test_assess_hardware_fit_exact_target_keeps_model_fit(self):
        resources = [{"hardware": "NVIDIA T4", "device_count": 2, "peak_vram_gb_per_device": 12.0}]
        model_fit = {"hardware": "NVIDIA T4", "status": "fits", "bottleneck": "None."}
        result = assess_hardware_fit(TARGET_HARDWARE, resources, model_fit)
        self.assertEqual(result["status"], "fits")

    def test_assess_hardware_fit_a100_likely_fits_with_headroom(self):
        resources = [{"hardware": "NVIDIA A100", "device_count": 1, "peak_vram_gb_per_device": 10.5}]
        result = assess_hardware_fit(TARGET_HARDWARE, resources)
        self.assertEqual(result["status"], "likely_fits")
        self.assertIn("bf16", result["bottleneck"])

    def test_assess_hardware_fit_exceeding_vram_does_not_fit(self):
        resources = [{"hardware": "NVIDIA A100", "device_count": 1, "peak_vram_gb": 48.0}]
        result = assess_hardware_fit(TARGET_HARDWARE, resources)
        self.assertEqual(result["status"], "does_not_fit")
        self.assertIn("48 GB", result["bottleneck"])

    def test_assess_hardware_fit_unknown_when_vram_missing(self):
        resources = [{"hardware": "NVIDIA A100", "device_count": 1, "peak_vram_gb_per_device": None}]
        result = assess_hardware_fit(TARGET_HARDWARE, resources)
        self.assertEqual(result["status"], "unknown")

    def test_verify_artifact_access_handles_no_url(self):
        self.assertEqual(
            verify_artifact_access("Authors mention internal scripts only."),
            {"access_verified": False, "access_status": "no_url"},
        )

    def test_verify_artifact_access_handles_bare_github_url(self):
        ok_resp = MagicMock()
        ok_resp.status = 200
        ok_resp.__enter__.return_value = ok_resp
        ok_resp.__exit__.return_value = False
        with patch("nodes.analysis_node.urlopen", return_value=ok_resp) as mock_open:
            result = verify_artifact_access("github.com/rosa-paper/rosa")
        self.assertEqual(result, {"access_verified": True, "access_status": "200"})
        self.assertEqual(mock_open.call_args.args[0].full_url, "https://github.com/rosa-paper/rosa")

    def test_verify_artifact_access_falls_back_from_head_405_to_get(self):
        head_err = HTTPError("https://github.com/org/repo", 405, "Method Not Allowed", {}, None)
        ok_resp = MagicMock()
        ok_resp.status = 200
        ok_resp.__enter__.return_value = ok_resp
        ok_resp.__exit__.return_value = False
        with patch("nodes.analysis_node.urlopen", side_effect=[head_err, ok_resp]) as mock_open:
            result = verify_artifact_access("Code at https://github.com/org/repo.")
        self.assertEqual(result, {"access_verified": True, "access_status": "200"})
        self.assertEqual(mock_open.call_count, 2)
        self.assertEqual(mock_open.call_args_list[0].args[0].method, "HEAD")
        self.assertEqual(mock_open.call_args_list[1].args[0].method, "GET")

    def test_analyze_manifest_resume_skips_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "analysis").mkdir()
            (run_dir / "p1.json").write_text("{}", encoding="utf-8")
            (run_dir / "p2.json").write_text("{}", encoding="utf-8")
            (run_dir / "analysis" / "p1.json").write_text('{"cached": true}\n', encoding="utf-8")
            manifest = run_dir / "manifest.json"
            manifest.write_text(json.dumps([
                {"id": "W1", "title": "Paper 1", "pdf_url": None, "status": "parsed", "json": "p1.json"},
                {"id": "W2", "title": "Paper 2", "pdf_url": None, "status": "parsed", "json": "p2.json"},
            ]), encoding="utf-8")
            with patch("nodes.analysis_node.analysis_node", return_value={"experiments": []}) as mock_node:
                outputs = analyze_manifest(manifest, resume=True, verify_artifacts=False)
            self.assertEqual(len(outputs), 2)
            mock_node.assert_called_once()
            self.assertEqual(mock_node.call_args.args[0].name, "p2.json")


class TestRerankPlans(unittest.TestCase):
    def test_rerank_orders_by_hardware_verified_code_proposal_and_runs(self):
        plans = [
            {
                "paper_id": "W_unknown",
                "title": "Unknown HW",
                "suggested_experiment_ids": ["e1"],
                "candidate_experiments": [{
                    "experiment_id": "e1",
                    "hardware_fit": [{"status": "unknown"}],
                    "artifacts": [{"kind": "code", "access_verified": False}],
                    "proposals": [],
                    "required_runs": ["r1"],
                }],
            },
            {
                "paper_id": "W_likely_verified",
                "title": "Likely Fits Verified",
                "suggested_experiment_ids": ["e1"],
                "candidate_experiments": [{
                    "experiment_id": "e1",
                    "hardware_fit": [{"status": "likely_fits"}],
                    "artifacts": [{"kind": "code", "access_verified": True}],
                    "proposals": [{"id": "p1"}],
                    "required_runs": ["r1", "r2"],
                }],
            },
            {
                "paper_id": "W_does_not_fit",
                "title": "Too Big",
                "suggested_experiment_ids": ["e1"],
                "candidate_experiments": [{
                    "experiment_id": "e1",
                    "hardware_fit": [{"status": "does_not_fit"}],
                    "artifacts": [{"kind": "code", "access_verified": True}],
                    "proposals": [{"id": "p1"}],
                    "required_runs": ["r1"],
                }],
            },
        ]
        ranked = rerank_plans(plans)
        self.assertEqual([r["paper_id"] for r in ranked], ["W_likely_verified", "W_unknown", "W_does_not_fit"])

    def test_reproduction_plan_prefers_proposals_on_coverage_tie(self):
        report = {
            "paper_id": "W_tie",
            "title": "Tie Paper",
            "experiments": [
                {
                    "id": "experiment-1",
                    "experiment": "Main without proposal",
                    "importance": "main",
                    "required_runs": ["run-a"],
                    "reproduction_scope": {"original_setup": "s1", "reduced_setup": None, "claim_retained": None},
                    "hardware_fit": [{"hardware": "NVIDIA T4", "status": "unknown", "bottleneck": "none"}],
                    "artifacts": [],
                    "missing_information": [],
                },
                {
                    "id": "experiment-2",
                    "experiment": "Supporting with proposal",
                    "importance": "supporting",
                    "required_runs": ["run-b"],
                    "reproduction_scope": {"original_setup": "s2", "reduced_setup": None, "claim_retained": None},
                    "hardware_fit": [{"hardware": "NVIDIA T4", "status": "unknown", "bottleneck": "none"}],
                    "artifacts": [],
                    "missing_information": [],
                },
            ],
            "contributions": [
                {
                    "id": "contribution-1",
                    "claim": "Claim 1",
                    "sources": ["p.1"],
                    "evidence": [{"kind": "table", "source": "Table 1", "scope": "all", "experiment_ids": ["experiment-1", "experiment-2"]}],
                    "proposals": [{"id": "p1", "experiment_id": "experiment-2"}],
                },
            ],
        }
        plan = reproduction_plan(report)
        self.assertEqual(plan["suggested_experiment_ids"], ["experiment-2"])

    def test_rerank_detects_proposal_on_non_top_candidate(self):
        plans = [
            {
                "paper_id": "W_no_proposal",
                "title": "No Proposal",
                "suggested_experiment_ids": ["e1"],
                "candidate_experiments": [{
                    "experiment_id": "e1",
                    "hardware_fit": [{"status": "unknown"}],
                    "artifacts": [{"kind": "code", "access_verified": True}],
                    "proposals": [],
                    "required_runs": ["r1"],
                }],
            },
            {
                "paper_id": "W_non_top_proposal",
                "title": "Proposal On Non-Top Candidate",
                "suggested_experiment_ids": ["e1"],
                "candidate_experiments": [
                    {
                        "experiment_id": "e1",
                        "hardware_fit": [{"status": "unknown"}],
                        "artifacts": [{"kind": "code", "access_verified": True}],
                        "proposals": [],
                        "required_runs": ["r1", "r2", "r3"],
                    },
                    {
                        "experiment_id": "e2",
                        "hardware_fit": [{"status": "unknown"}],
                        "artifacts": [],
                        "proposals": [{"id": "p1"}],
                        "required_runs": ["r4"],
                    },
                ],
            },
        ]
        ranked = rerank_plans(plans)
        self.assertEqual([r["paper_id"] for r in ranked], ["W_non_top_proposal", "W_no_proposal"])
        self.assertTrue(ranked[0]["has_proposal"])
        self.assertFalse(ranked[1]["has_proposal"])


if __name__ == "__main__":
    unittest.main()
