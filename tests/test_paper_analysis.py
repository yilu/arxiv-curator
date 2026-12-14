import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import feishu_notify
import paper_analysis as analysis
import recommend


def article(n=1):
    return {
        "id": f"2612.{n:05d}v1", "title": f"Study {n}", "authors": ["A. Physicist"],
        "summary": f"Original abstract {n}.", "published_date": "2026-12-01",
        "vector_matches": [{"liked_paper_id": "nearby", "score": 0.71}],
        "matching_keywords": ["RIXS"], "categories": [],
    }


def ranking(paper):
    return {
        "id": paper["id"], "score": 0.88, "finding": "A calculation predicts a split peak.",
        "method": "Cluster model", "reason": "Compare the predicted splitting with RIXS.",
        "suggested_keywords": ["multiplets"],
    }


def response(data):
    result = Mock(status_code=200)
    parts = [{"thought": True, "text": "internal"}, {"text": json.dumps(data)}]
    result.json.return_value = {"candidates": [{"content": {"parts": parts}, "finishReason": "STOP"}]}
    return result


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.client = analysis.FreeGemini("test-free-key")
        self.liked = {"nearby": "Local excitations"}
        wait = patch.object(analysis.time, "sleep")
        wait.start()
        self.addCleanup(wait.stop)

    @patch("requests.post")
    def test_quota_falls_back_once_and_counts_attempts(self, post):
        paper = article()
        post.side_effect = [Mock(status_code=429), response([ranking(paper)])]
        analysis.rank_papers([paper], self.liked, self.client)
        self.assertEqual(paper["analysis_model"], "gemini-3.8-flash")
        self.assertEqual(self.client.remaining, analysis.LLM_DAILY_LIMIT - 2)
        self.assertFalse(self.client.available("gemini-4-hydrogen"))
        for call in post.call_args_list:
            self.assertNotIn("test-free-key", call.args[0])
            self.assertEqual(call.kwargs["headers"]["x-goog-api-key"], "test-free-key")
            self.assertIn("Local excitations", str(call.kwargs["json"]))

    @patch("requests.post")
    def test_partial_results_only_retry_missing_and_invalid_ids(self, post):
        a, b = article(1), article(2)
        post.side_effect = [response([ranking(a), ranking(b) | {"score": 8}, ranking(article(3))]),
                            response([ranking(b)])]
        analysis.rank_papers([a, b], self.liked, self.client)
        retry = json.loads(post.call_args.kwargs["json"]["contents"][0]["parts"][0]["text"])
        self.assertEqual([p["id"] for p in retry], [b["id"]])
        self.assertEqual(a["analysis_model"], "gemini-4-hydrogen")
        self.assertEqual(b["analysis_model"], "gemini-3.8-flash")

    @patch("requests.post", return_value=Mock(status_code=402))
    @patch("paper_analysis.pdf_pages")
    def test_billing_error_stops_all_network_analysis(self, get_pdf, post):
        papers = [article(n) for n in range(8)]
        analysis.rank_papers(papers, self.liked, self.client)
        analysis.enrich_papers(papers, self.client)
        self.assertEqual(post.call_count, 1)
        get_pdf.assert_not_called()
        self.assertTrue(all(p["analysis_model"] == "local" for p in papers))
        digest = "\n".join(feishu_notify.format_messages(papers))
        self.assertIn("Local match", digest)
        for p in papers:
            self.assertEqual(digest.count(p["summary"]), 1)

    @patch("requests.post")
    def test_timeouts_use_the_backup_without_logging_sensitive_errors(self, post):
        import requests
        from contextlib import redirect_stdout
        from io import StringIO

        item = article()
        post.side_effect = [requests.ReadTimeout("test-free-key"), response([ranking(item)])]
        output = StringIO()
        with redirect_stdout(output):
            analysis.rank_papers([item], self.liked, self.client)
        self.assertEqual(item["analysis_model"], "gemini-3.8-flash")
        self.assertIn("ReadTimeout", output.getvalue())
        self.assertNotIn("test-free-key", output.getvalue())

    @patch("requests.post")
    def test_no_key_and_exhausted_budget_both_work_offline(self, post):
        self.client.remaining = 0
        expired = analysis.FreeGemini("test-free-key")
        expired.deadline = 0
        for client in [analysis.FreeGemini(None), self.client, expired]:
            p = article()
            analysis.rank_papers([p], self.liked, client)
            self.assertEqual(p["score"], 0.71)
            self.assertEqual(p["analysis_model"], "local")
        post.assert_not_called()

    def test_reading_note_needs_the_exact_quote_on_the_cited_page(self):
        pages = {2: "These spectra were measured at low temperature using soft x-rays."}
        item = {"page": 2, "evidence": "spectra were measured at low temperature",
                "note": "Check the measurement temperature."}
        self.assertEqual(analysis.verified_note(item, pages), item)
        for change in ({"page": 1}, {"page": "2"}, {"evidence": "spectra were measured at high temperature"}):
            self.assertIsNone(analysis.verified_note(item | change, pages))

    @patch("paper_analysis.pdf_pages", return_value={3: "The calculation excludes the elastic scattering contribution."})
    @patch("requests.post")
    def test_digest_and_site_keep_sources_with_a_bounded_shortlist(self, post, get_pdf):
        papers = [article(n) for n in range(5)]
        note = {"page": 3, "note": "The elastic contribution was excluded.",
                "evidence": "calculation excludes the elastic scattering contribution"}
        post.side_effect = [response([ranking(p) for p in papers])] + [response(note) for _ in range(3)]
        analysis.rank_papers(papers, self.liked, self.client)
        analysis.enrich_papers(papers, self.client)
        self.assertEqual(get_pdf.call_count, 3)
        digest = "\n".join(feishu_notify.format_messages(papers))
        self.assertIn("Reading shortlist", digest)
        self.assertIn("Cluster model", digest)
        self.assertIn("Relevance", digest)
        self.assertEqual(digest.count("#page=3"), 3)
        for p in papers:
            self.assertEqual(digest.count(p["summary"]), 1)
        papers[0]["finding"] = "<script>alert(0)</script>"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(recommend.__file__).resolve().parents[1]
            previous = Path.cwd()
            try:
                os.chdir(tmp)
                Path("templates").symlink_to(root / "templates", target_is_directory=True)
                recommend.generate_site([], {p["id"]: p for p in papers})
                html = Path("dist/2026-12.html").read_text()
            finally:
                os.chdir(previous)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("#page=3", html)
        self.assertIn(note["evidence"], html)

    @patch("recommend.get_papers_from_dmrg_site", return_value=set())
    @patch("recommend.get_papers_from_followed_authors", return_value=[])
    @patch("recommend.get_recent_papers")
    @patch("requests.post")
    def test_local_delivery_is_not_repeated_on_next_run(self, post, feed, authors, dmrg):
        feed.return_value = [SimpleNamespace(
            entry_id="https://arxiv.org/abs/2612.00001v1", published=datetime(2026, 12, 1, tzinfo=timezone.utc),
            title="RIXS", summary="Spectrum", authors=[], categories=[], doi=None,
        )]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"GEMINI_FREE_API_KEY": ""}):
            previous = Path.cwd()
            try:
                os.chdir(tmp)
                Path("keywords.json").write_text('["RIXS"]')
                first, entries = recommend.update_archive()
                second, _ = recommend.update_archive()
            finally:
                os.chdir(previous)
        self.assertEqual(first, ["2612.00001v1"])
        self.assertEqual(entries[first[0]]["analysis_model"], "local")
        self.assertEqual(second, [])
        post.assert_not_called()
