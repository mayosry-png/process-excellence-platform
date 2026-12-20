from __future__ import annotations

from app import db
from app.config import Settings
from app.pipeline import ingest_file, run_pipeline, summary_text


def test_end_to_end_pipeline(generated_log, tmp_path):
    settings = Settings(
        db_path=tmp_path / "pipeline.db",
        sla_hours=24.0,
        end_activities=("Case Closed",),
        stage_sla_hours={"Legal Review": 8.0},
    )
    conn = db.connect(settings.db_path)
    ingest = ingest_file(conn, generated_log, settings)
    meta = ingest.as_dict()
    meta["events"] = ingest.rows_loaded
    meta["synthetic"] = True

    result = run_pipeline(conn, settings, ingest_meta=meta, output_dir=tmp_path / "reports")
    assert result.html_path.exists()
    assert result.markdown_path.exists()

    bundle = result.bundle
    assert bundle["ingest"]["cases"] == ingest.cases
    assert bundle["bottlenecks"]["top_bottleneck"] is not None
    assert bundle["measure"]["sla"]["completed_cases"] > 0

    counts = db.table_counts(conn)
    assert counts["events"] == ingest.rows_loaded
    assert counts["findings"] >= 1
    assert counts["runs"] >= 2
    conn.close()

    text = summary_text(bundle)
    assert "SLA" in text and "bottlenecks" in text


def test_pipeline_without_events_raises(tmp_path):
    settings = Settings(db_path=tmp_path / "empty.db", sla_hours=24.0, end_activities=("Case Closed",))
    conn = db.connect(settings.db_path)
    try:
        run_pipeline(conn, settings, output_dir=None)
    except ValueError as error:
        assert "no events" in str(error).lower()
    else:  # pragma: no cover
        raise AssertionError("expected ValueError on an empty database")
