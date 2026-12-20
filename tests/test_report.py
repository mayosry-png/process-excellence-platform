from __future__ import annotations

from app.pipeline import build_bundle
from app.report import build_html, build_markdown, write_reports


def _meta(events):
    return {
        "source": "test",
        "synthetic": True,
        "rows_read": len(events),
        "events": len(events),
        "duplicates": 0,
        "rejected": 0,
        "cases": int(events["case_id"].nunique()),
        "activities": int(events["activity"].nunique()),
        "period": f"{events['ts'].min():%Y-%m-%d} to {events['ts'].max():%Y-%m-%d}",
    }


def test_markdown_has_the_required_sections(small_events, settings):
    bundle = build_bundle(small_events, settings, _meta(small_events))
    markdown = build_markdown(bundle)
    for heading in (
        "# Business analysis report",
        "## Executive summary",
        "## 2. Process performance",
        "## 3. Actual vs SLA by stage",
        "## 4. Bottlenecks",
        "## 5. Rework",
        "## 7. Recommendations",
        "## 8. Limits of this analysis",
    ):
        assert heading in markdown


def test_html_is_self_contained(small_events, settings):
    bundle = build_bundle(small_events, settings, _meta(small_events))
    html = build_html(bundle)
    assert html.startswith("<!doctype html>")
    assert "<svg" in html  # charts are inline
    # The only http strings allowed are XML namespace identifiers, never fetched assets.
    for marker in ('src="http', "href=\"http", "src='http", "@import", "cdn."):
        assert marker not in html
    assert "<script" not in html


def test_reports_are_written(small_events, settings, tmp_path):
    bundle = build_bundle(small_events, settings, _meta(small_events))
    paths = write_reports(bundle, tmp_path / "reports")
    assert paths["html"].exists() and paths["markdown"].exists()
    assert paths["html"].stat().st_size > 1000
