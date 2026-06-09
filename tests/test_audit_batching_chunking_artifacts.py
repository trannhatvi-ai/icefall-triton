def test_audit_chunk_result_reports_pending_for_missing_optional(tmp_path, monkeypatch):
    from scripts.triton_asr import audit_batching_chunking_artifacts as audit

    monkeypatch.setattr(audit, "ROOT", tmp_path)

    row = audit.audit_chunk_result(tmp_path / "missing.json", required=False, expected_strategy="fixed")

    assert row["status"] == "pending"
    assert row["required"] is False


def test_audit_chunk_result_extracts_best_wer(tmp_path, monkeypatch):
    import json

    from scripts.triton_asr import audit_batching_chunking_artifacts as audit

    monkeypatch.setattr(audit, "ROOT", tmp_path)
    path = tmp_path / "chunk.json"
    path.write_text(
        json.dumps(
            {
                "chunk_strategy": "fixed",
                "rows": [
                    {"chunk_seconds": 15.0, "wer": 0.2, "cer": 0.1, "boundary_risk": "normal"},
                    {"chunk_seconds": 30.0, "wer": 0.3, "cer": 0.2, "boundary_risk": "review"},
                ],
            }
        ),
        encoding="utf-8",
    )

    row = audit.audit_chunk_result(path, required=True, expected_strategy="fixed")

    assert row["status"] == "ready"
    assert "best_chunk=15.0" in row["evidence"]
