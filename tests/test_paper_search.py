"""Offline unit tests for paper search, hybrid RRF, filters, and planning."""

import unittest
from datetime import date
from unittest.mock import patch

from pydantic import ValidationError

from nodes.paper_search_node import DEFAULT_LOOKBACK_YEARS, PaperSearchInput, paper_search_node
from nodes.reproduction_plan_node import reproduction_plan
from tools.search_openalex import (
    CODE_SIGNAL,
    REVIEW_TITLE,
    SearchArgumentError,
    decode_abstract,
    extract_code_urls,
    search_papers,
    semantic_results,
)


def _work(wid: str, title: str, *, year: int = 2024, work_type: str = "article",
          abstract_idx: dict | None = None, pdf_url: str | None = "https://example.com/p.pdf") -> dict:
    return {
        "id": f"https://openalex.org/{wid}",
        "display_name": title,
        "type": work_type,
        "publication_year": year,
        "doi": f"https://doi.org/10.1000/{wid}",
        "best_oa_location": {"pdf_url": pdf_url, "landing_page_url": f"https://example.com/{wid}"},
        "primary_location": {"source": {"display_name": "ACL", "type": "conference"}},
        "parent_works": [],
        "abstract_inverted_index": abstract_idx,
    }


def _inverted(text: str) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for pos, word in enumerate(text.split()):
        index.setdefault(word, []).append(pos)
    return index


class TestPaperSearchNormal(unittest.TestCase):
    def test_decode_abstract_reconstructs_order(self):
        idx = {"world": [1], "hello": [0], "again": [2]}
        self.assertEqual(decode_abstract(idx), "hello world again")
        self.assertIsNone(decode_abstract(None))
        self.assertIsNone(decode_abstract({}))

    def test_default_five_year_lookback_and_hybrid_flags(self):
        expected_start = date.today().year - DEFAULT_LOOKBACK_YEARS + 1
        with patch("nodes.paper_search_node.search_papers", return_value={"papers": []}) as mock_search:
            paper_search_node(PaperSearchInput(field="NLP", topic="peft", top_k=5))
        kwargs = mock_search.call_args.kwargs
        self.assertEqual(kwargs["start_year"], expected_start)
        self.assertIsNone(kwargs["end_year"])
        self.assertTrue(kwargs["open_access_only"])
        self.assertTrue(kwargs["require_code_links"])
        self.assertIn("2x NVIDIA T4 16GB", kwargs["semantic_query"])
        self.assertIn("artifacts", kwargs["resource_queries"])

        with patch("nodes.paper_search_node.search_papers", return_value={"papers": []}) as mock_search:
            paper_search_node(PaperSearchInput(query="lora", top_k=5))
        self.assertFalse(mock_search.call_args.kwargs["require_code_links"])

    def test_custom_topic_is_quoted(self):
        with patch("nodes.paper_search_node.search_papers", return_value={"papers": []}) as mock_search:
            paper_search_node(PaperSearchInput(field="NLP", topic="speculative decoding", top_k=5))
        self.assertEqual(mock_search.call_args.kwargs["query"], '"speculative decoding"')

    def test_hybrid_rrf_prefers_overlap_and_code_signal(self):
        w_both = _work("W1", "Both Channels No Code")
        w_lex_code = _work(
            "W2", "Lexical With Code",
            abstract_idx=_inverted("Code is available at https://github.com/org/repo"),
        )
        w_lex_plain = _work("W3", "Lexical Plain")
        w_sem_only = _work("W4", "Semantic Only")

        def fake_get_results(endpoint, **params):
            if "search.semantic" in params:
                self.assertNotIn("search", params)
                self.assertNotIn("search.title_abstract_keywords", params)
                self.assertIn("type:article|preprint|conference-paper", params.get("filter", ""))
                self.assertIn("is_oa:true", params.get("filter", ""))
                return [w_both, w_sem_only]
            search = params.get("search", "")
            if "github.com" in search:
                return [w_lex_code]
            return [w_both, w_lex_code, w_lex_plain]

        with patch("tools.search_openalex.get_results", side_effect=fake_get_results):
            res = search_papers(
                query='"PEFT"',
                field_query='"natural language processing"',
                resource_queries={"artifacts": '"github.com"'},
                semantic_query="PEFT reproducible on 2x T4",
                open_access_only=True,
                limit=4,
            )

        ids = [p["id"].rsplit("/", 1)[-1] for p in res["papers"]]
        # Paper found in both channels must rank #1 even without code signal.
        self.assertEqual(ids[0], "W1")
        # Code-signal paper must rank ahead of plain single-channel papers.
        self.assertEqual(ids[1], "W2")
        self.assertIn("W4", ids)
        by_id = {p["id"].rsplit("/", 1)[-1]: p for p in res["papers"]}
        self.assertTrue(by_id["W2"]["has_code_signal"])
        self.assertFalse(by_id["W3"]["has_code_signal"])
        self.assertIn("semantic", by_id["W4"]["retrieval_ranks"])


class TestPaperSearchEdgeCases(unittest.TestCase):
    def test_review_title_regex(self):
        for title in (
            "A Systematic Review of LoRA Methods",
            "PEFT for LLMs: A Critical Review and Assessment",
            "A Systematic Mapping Study of PEFT Approaches",
            "Comprehensive Survey of Vision Transformers",
            "A Roadmap for Efficient LLMs",
            "Roadmap on Vision-Language Models",
            "Roadmap to General AI",
            "A Tutorial on LoRA",
            "Tutorial: Parameter-Efficient Fine-Tuning",
            "LoRA: A Tutorial",
        ):
            with self.subTest(title=title):
                self.assertIsNotNone(REVIEW_TITLE.search(title))

        for non_review in (
            "ROSA: Random Subspace Adaptation for Efficient Fine-Tuning",
            "Peer Review Prediction Using Transformers",
            "Review-Guided Sentiment Classification",
            "Self-Supervised Learning Without Roadmaps",
        ):
            with self.subTest(non_review=non_review):
                self.assertIsNone(REVIEW_TITLE.search(non_review))

    def test_extract_code_urls(self):
        self.assertEqual(extract_code_urls(None), [])
        self.assertEqual(extract_code_urls(""), [])
        text = (
            "Code at (http://www.github.com/Org/Repo/), also https://github.com/Org/Repo. "
            r"LaTeX: \href{https://github.com/PLAID-lib/plaid}{github.com/PLAID-lib/plaid}. "
            "Weights: huggingface.co/org/model; mirror: https://gitlab.com/group/sub/repo' "
            "Ignore https://github.com/onlyowner and https://github.com/ and https://mygithub.com/a/b."
        )
        self.assertEqual(
            extract_code_urls(text),
            [
                "https://github.com/Org/Repo",
                "https://github.com/PLAID-lib/plaid",
                "https://huggingface.co/org/model",
                "https://gitlab.com/group/sub/repo",
            ],
        )

    def test_require_code_links_filters_and_attaches_urls(self):
        w_no_url = _work("W1", "No Code URL", abstract_idx=_inverted("Code is available upon request."))
        w_bare_host = _work("W2", "Bare Host", abstract_idx=_inverted("See https://github.com/onlyowner."))
        w_valid = _work("W3", "Valid Code", abstract_idx=_inverted("Repo: https://github.com/org/repo."))

        def fake_get_results(endpoint, **params):
            self.assertIn("abstract_inverted_index", params["select"])
            filt = params.get("filter", "")
            self.assertIn("type:article|preprint|conference-paper", filt)
            self.assertIn("is_oa:true", filt)
            self.assertIn("abstract.search:github.com|gitlab.com|huggingface.co", filt)
            return [w_no_url, w_bare_host, w_valid]

        with patch("tools.search_openalex.get_results", side_effect=fake_get_results):
            res = search_papers(
                query='"PEFT"',
                open_access_only=True,
                require_code_links=True,
                include_abstract=False,
                limit=2,
            )

        self.assertEqual([p["id"].rsplit("/", 1)[-1] for p in res["papers"]], ["W3"])
        self.assertEqual(res["papers"][0]["code_urls"], ["https://github.com/org/repo"])
        self.assertNotIn("abstract", res["papers"][0])

    def test_require_code_links_hybrid_and_pdf_preference(self):
        w_no_pdf = _work(
            "W1", "No PDF",
            abstract_idx=_inverted("Code at https://github.com/org/nopdf"),
            pdf_url=None,
        )
        w_with_pdf = _work(
            "W2", "With PDF",
            abstract_idx=_inverted("Code at https://huggingface.co/org/withpdf"),
            pdf_url="https://example.com/withpdf.pdf",
        )
        w_no_code = _work("W3", "No Code", abstract_idx=_inverted("No repository link here."))

        def fake_get_results(endpoint, **params):
            filt = params.get("filter", "")
            if "search.semantic" in params:
                self.assertNotIn("abstract.search:", filt)
                return [w_no_code, w_no_pdf, w_with_pdf]
            self.assertIn("abstract.search:github.com|gitlab.com|huggingface.co", filt)
            if "github.com" in params.get("search", ""):
                return [w_no_pdf, w_with_pdf]
            return [w_no_code, w_no_pdf, w_with_pdf]

        with patch("tools.search_openalex.get_results", side_effect=fake_get_results):
            res = search_papers(
                query='"PEFT"',
                resource_queries={"artifacts": '"github.com"'},
                semantic_query="PEFT",
                open_access_only=True,
                require_code_links=True,
                limit=5,
            )

        ids = [p["id"].rsplit("/", 1)[-1] for p in res["papers"]]
        self.assertEqual(ids, ["W2", "W1"])
        self.assertEqual(res["papers"][0]["code_urls"], ["https://huggingface.co/org/withpdf"])
        self.assertEqual(res["papers"][1]["code_urls"], ["https://github.com/org/nopdf"])

    def test_code_signal_regex(self):
        self.assertIsNotNone(CODE_SIGNAL.search("See https://github.com/rosa-paper/rosa"))
        self.assertIsNotNone(CODE_SIGNAL.search("Models on https://huggingface.co/org/model"))
        self.assertIsNotNone(CODE_SIGNAL.search("Our code is available upon acceptance."))
        self.assertIsNone(CODE_SIGNAL.search("We propose a fast algorithm for LoRA."))

    def test_explicit_end_year_without_start_year_skips_default(self):
        with patch("nodes.paper_search_node.search_papers", return_value={"papers": []}) as mock_search:
            paper_search_node(PaperSearchInput(field="ML", topic="classification", end_year=2019))
        self.assertIsNone(mock_search.call_args.kwargs["start_year"])
        self.assertEqual(mock_search.call_args.kwargs["end_year"], 2019)

    def test_explicit_start_year_overrides_default(self):
        with patch("nodes.paper_search_node.search_papers", return_value={"papers": []}) as mock_search:
            paper_search_node(PaperSearchInput(field="ML", topic="classification", start_year=2018))
        self.assertEqual(mock_search.call_args.kwargs["start_year"], 2018)

    def test_semantic_query_truncation_and_limit_cap(self):
        long_query = "a" * 2500
        with patch("tools.search_openalex.get_results", return_value=[]) as mock_get:
            semantic_results(long_query, limit=120, select="id,display_name", filters=["is_oa:true"])
        params = mock_get.call_args.kwargs
        self.assertEqual(len(params["search.semantic"]), 2000)
        self.assertEqual(params["per_page"], 50)

    def test_missing_abstract_and_pdf_url_do_not_crash(self):
        empty_work = _work("W9", "No Abstract Or PDF", abstract_idx=None, pdf_url=None)
        empty_work["best_oa_location"] = None
        with patch("tools.search_openalex.get_results", return_value=[empty_work]):
            res = search_papers(query='"PEFT"', limit=1)
        paper = res["papers"][0]
        self.assertIsNone(paper["abstract"])
        self.assertIsNone(paper["pdf_url"])

    def test_empty_results_return_cleanly(self):
        with patch("tools.search_openalex.get_results", return_value=[]):
            res = search_papers(
                query='"PEFT"',
                resource_queries={"artifacts": '"github.com"'},
                semantic_query="PEFT",
                limit=5,
            )
        self.assertEqual(res["papers"], [])

    def test_review_entries_filtered_in_semantic_results(self):
        works = [
            _work("W1", "A Survey of PEFT", work_type="article"),
            _work("W2", "Regular Title", work_type="review"),
            _work("W3", "ROSA: Random Subspace Adaptation"),
        ]
        with patch("tools.search_openalex.get_results", return_value=works):
            results = semantic_results("PEFT", limit=5, select="id,display_name,type", filters=[])
        self.assertEqual([w["id"].rsplit("/", 1)[-1] for _, w in results], ["W3"])

    def test_input_validation_errors(self):
        with self.assertRaises(ValidationError):
            PaperSearchInput(field="NLP")
        with self.assertRaises(ValidationError):
            PaperSearchInput(field="NLP", topic="   ")
        with self.assertRaises(ValidationError):
            PaperSearchInput(field="NLP", topic="peft", query="lora")
        with self.assertRaises(SearchArgumentError):
            search_papers(query="lora", conference="ACL", journal="TACL")
        with self.assertRaises(SearchArgumentError):
            search_papers(query="lora", start_year=2025, end_year=2023)

    def test_reproduction_plan_requires_contributions_and_prefers_main(self):
        with self.assertRaises(ValueError):
            reproduction_plan({"experiments": []})
        report = {
            "paper_id": "W1",
            "title": "Sample",
            "experiments": [
                {
                    "id": "e1", "experiment": "Ablation", "importance": "ablation",
                    "required_runs": ["r1"], "reproduction_scope": {}, "hardware_fit": [],
                    "missing_information": [],
                },
                {
                    "id": "e2", "experiment": "Main", "importance": "main",
                    "required_runs": ["r2"], "reproduction_scope": {}, "hardware_fit": [],
                    "missing_information": [],
                },
            ],
            "contributions": [
                {
                    "id": "c1", "claim": "Main claim", "sources": ["Table 1"],
                    "evidence": [
                        {"kind": "table", "source": "Table 1", "scope": "all", "experiment_ids": ["e1", "e2"]}
                    ],
                }
            ],
        }
        plan = reproduction_plan(report)
        self.assertEqual(plan["suggested_experiment_ids"], ["e2"])

    def test_field_query_combines_topic_in_title_abstract_keywords(self):
        captured = []

        def fake_get_results(endpoint, **params):
            captured.append(params)
            return []

        with patch("tools.search_openalex.get_results", side_effect=fake_get_results):
            search_papers(
                query='"classification" AND "machine learning"',
                field_query='"machine learning" OR "statistical learning"',
                limit=5,
            )

        self.assertEqual(
            captured[0]["search.title_abstract_keywords"],
            '("machine learning" OR "statistical learning") AND ("classification" AND "machine learning")',
        )

    def test_conference_falls_back_to_source_lookup(self):
        captured_filters = []

        def fake_get_results(endpoint, **params):
            if endpoint == "sources":
                return [{"id": "https://openalex.org/S4306419644", "display_name": "International Conference on Machine Learning", "works_count": 21735}]
            captured_filters.append(params.get("filter", ""))
            return []

        with (
            patch("tools.search_openalex.conference_proceedings", return_value=[]),
            patch("tools.search_openalex.get_results", side_effect=fake_get_results),
        ):
            search_papers(query="classification", conference="ICML", limit=5)

        self.assertIn("primary_location.source.id:S4306419644", captured_filters[0])


if __name__ == "__main__":
    unittest.main()
