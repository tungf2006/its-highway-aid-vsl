"""Unit and integration tests for Tier 3 DevOps: manifest, data health, and deployment config."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from scripts.run_full_evaluation import run_full_evaluation
from scripts.run_pipeline_demo import main as run_demo
from src.common.config import PROJECT_ROOT
from src.tv5_eval_dashboard.manifest import (
    build_experiment_manifest,
    compute_file_sha256,
    evaluate_data_health,
    get_git_metadata,
    infer_data_source,
    load_experiment_manifest,
    write_experiment_manifest,
)
from src.tv5_eval_dashboard.theme import render_data_health_badge_html


def test_compute_file_sha256_and_git_metadata(tmp_path: Path) -> None:
    """SHA-256 helper hashes deterministically and git metadata degrades gracefully."""
    sample = tmp_path / "sample.txt"
    sample.write_text("its-highway-aid-vsl", encoding="utf-8")
    h1 = compute_file_sha256(sample)
    h2 = compute_file_sha256(sample)
    assert len(h1) == 64
    assert h1 == h2

    # Outside a git repo (tmp_path) must degrade cleanly without raising.
    non_git = get_git_metadata(project_root=tmp_path)
    assert non_git["commit_sha"] == "unknown"
    assert non_git["short_sha"] == "unknown"
    assert non_git["branch"] == "unknown"
    assert non_git["is_dirty"] is None

    # Inside the real repo should return valid metadata dict.
    real_git = get_git_metadata(project_root=PROJECT_ROOT)
    assert "commit_sha" in real_git and "short_sha" in real_git


def test_infer_data_source_mock_real_and_metadata(tmp_path: Path) -> None:
    """Data source inference distinguishes mock, SUMO XML, non-mock IDs, and metadata override."""
    proc_dir = tmp_path / "processed"
    raw_dir = tmp_path / "raw"
    proc_dir.mkdir()
    raw_dir.mkdir()

    mock_df = pd.DataFrame([{"scenario_id": "vn_standard_medium_acc2"}])
    res_mock = infer_data_source(mock_df, proc_dir, raw_dir=raw_dir)
    assert res_mock["source_type"] == "mock"
    assert "Mock" in res_mock["label"]

    real_df = pd.DataFrame([{"scenario_id": "sumo_custom_run_01"}])
    res_real = infer_data_source(real_df, proc_dir, raw_dir=raw_dir)
    assert res_real["source_type"] == "sumo_real"
    assert "SUMO Real" in res_real["label"]

    (raw_dir / "e1_S00.xml").write_text("<detector/>", encoding="utf-8")
    res_xml = infer_data_source(mock_df, proc_dir, raw_dir=raw_dir)
    assert res_xml["source_type"] == "sumo_real"

    (proc_dir / "source_metadata.json").write_text(
        json.dumps({"source": "mock", "reason": "explicit override"}), encoding="utf-8"
    )
    res_override = infer_data_source(real_df, proc_dir, raw_dir=raw_dir)
    assert res_override["source_type"] == "mock"
    assert res_override["reason"] == "explicit override"


def test_run_full_evaluation_generates_valid_manifest(tmp_path: Path) -> None:
    """run_full_evaluation writes experiment_manifest.json matching actual input CSV hashes."""
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    run_demo(processed_dir=proc_dir, output_dir=out_dir, duration_s=600)
    result = run_full_evaluation(
        processed_dir=proc_dir,
        output_dir=out_dir,
        strict_all_models=True,
    )

    manifest_path: Path = result["manifest_path"]
    assert manifest_path.is_file()
    loaded = load_experiment_manifest(out_dir)
    assert loaded is not None
    assert loaded["schema_version"] == "1.0"
    assert loaded["contract_validation"]["passed"] is True
    assert loaded["data_source"]["source_type"] == "mock"
    assert loaded["inputs"]["sensor_data.csv"]["sha256"] == compute_file_sha256(proc_dir / "sensor_data.csv")
    assert loaded["inputs"]["ground_truth.csv"]["sha256"] == compute_file_sha256(
        proc_dir / "ground_truth.csv"
    )
    assert "metrics_summary.csv" in loaded["outputs"]
    assert "vsl_kpi_summary.json" in loaded["outputs"]


def test_evaluate_data_health_synced_stale_and_corrupted(tmp_path: Path) -> None:
    """evaluate_data_health accurately flags synced, out-of-sync manifest, and contract failures."""
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    run_demo(processed_dir=proc_dir, output_dir=out_dir, duration_s=600)
    run_full_evaluation(processed_dir=proc_dir, output_dir=out_dir, strict_all_models=True)

    sensor_df = pd.read_csv(proc_dir / "sensor_data.csv")
    gt_df = pd.read_csv(proc_dir / "ground_truth.csv", keep_default_na=False)
    vsl_df = pd.read_csv(out_dir / "vsl_comparison.csv")
    preds = {
        m: pd.read_csv(out_dir / f"predictions_{m}.csv") for m in ("cal_orig", "cal_7", "cal_8", "rf", "mlp")
    }

    healthy = evaluate_data_health(
        processed_dir=proc_dir,
        output_dir=out_dir,
        sensor_df=sensor_df,
        gt_df=gt_df,
        vsl_df=vsl_df,
        predictions=preds,
    )
    assert healthy["contract_passed"] is True
    assert healthy["manifest_present"] is True
    assert healthy["manifest_in_sync"] is True
    assert healthy["passed_count"] == healthy["checked_count"] == 8

    # Mutate input CSV on disk without regenerating manifest -> out-of-sync.
    sensor_csv = proc_dir / "sensor_data.csv"
    sensor_csv.write_text(sensor_csv.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    stale = evaluate_data_health(
        processed_dir=proc_dir,
        output_dir=out_dir,
        sensor_df=sensor_df,
        gt_df=gt_df,
        vsl_df=vsl_df,
        predictions=preds,
    )
    assert stale["manifest_present"] is True
    assert stale["manifest_in_sync"] is False

    # Corrupt a DataFrame column -> contract failure reported with actionable error.
    bad_sensor = sensor_df.drop(columns=["speed_kmh"])
    broken = evaluate_data_health(
        processed_dir=proc_dir,
        output_dir=out_dir,
        sensor_df=bad_sensor,
        gt_df=gt_df,
        vsl_df=vsl_df,
        predictions=preds,
    )
    assert broken["contract_passed"] is False
    assert broken["table_status"]["sensor_data"].startswith("FAIL:")
    assert any("speed_kmh" in err for err in broken["errors"])


def test_build_and_write_manifest_roundtrip(tmp_path: Path) -> None:
    """Manual build_experiment_manifest + write/load roundtrip preserves summary fields."""
    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    proc_dir.mkdir()
    out_dir.mkdir()

    sensor_df = pd.DataFrame([{"scenario_id": "vn_standard_medium_acc2"}])
    gt_df = pd.DataFrame([{"scenario_id": "vn_standard_medium_acc2"}])
    summary_df = pd.DataFrame([{"model_name": "cal_8", "PI": 1.25}, {"model_name": "mlp", "PI": 0.95}])

    manifest = build_experiment_manifest(
        processed_dir=proc_dir,
        output_dir=out_dir,
        sensor_df=sensor_df,
        gt_df=gt_df,
        predictions_map={"cal_8": sensor_df, "mlp": sensor_df},
        summary_df=summary_df,
        vsl_kpi={"delay_reduction_pct": 18.5},
        project_root=tmp_path,
    )
    path = write_experiment_manifest(manifest, out_dir)
    loaded = load_experiment_manifest(out_dir)
    assert path.name == "experiment_manifest.json"
    assert loaded is not None
    assert loaded["summary"]["best_model_by_pi"] == "mlp"
    assert loaded["summary"]["vsl_delay_reduction_pct"] == 18.5

    # Malformed manifest file returns None cleanly.
    path.write_text("{invalid json", encoding="utf-8")
    assert load_experiment_manifest(out_dir) is None


def test_render_data_health_badge_html_states() -> None:
    """Sidebar Data Health HTML badge reflects mock/real, contract pass/fail, and sync states."""
    base: dict[str, Any] = {
        "source_type": "mock",
        "contract_passed": True,
        "checked_count": 8,
        "passed_count": 8,
        "manifest_present": True,
        "manifest_in_sync": True,
        "manifest_git_sha": "abc1234",
        "scenario_count": 4,
        "model_count": 5,
    }
    html_ok = render_data_health_badge_html(base)
    assert "MOCK DATA (DEMO)" in html_ok
    assert "CONTRACT PASS (8/8)" in html_ok
    assert "MANIFEST SYNCED • abc1234" in html_ok

    html_real_fail = render_data_health_badge_html(
        {
            **base,
            "source_type": "sumo_real",
            "contract_passed": False,
            "passed_count": 7,
            "manifest_in_sync": False,
        }
    )
    assert "SUMO REAL DATA" in html_real_fail
    assert "CONTRACT FAIL (7/8)" in html_real_fail
    assert "MANIFEST OUT-OF-SYNC" in html_real_fail

    html_no_manifest = render_data_health_badge_html(
        {**base, "manifest_present": False, "manifest_in_sync": None}
    )
    assert "CHƯA CÓ MANIFEST" in html_no_manifest


def test_deployment_and_ci_configuration_contracts() -> None:
    """Verify required Docker, Streamlit Cloud, and CI workflow files and directives exist."""
    streamlit_cfg = PROJECT_ROOT / ".streamlit" / "config.toml"
    dockerfile = PROJECT_ROOT / "Dockerfile"
    dockerignore = PROJECT_ROOT / ".dockerignore"
    compose = PROJECT_ROOT / "docker-compose.yml"
    cloud_entry = PROJECT_ROOT / "streamlit_app.py"
    ci_workflow = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"

    for required in (streamlit_cfg, dockerfile, dockerignore, compose, cloud_entry, ci_workflow):
        assert required.is_file(), f"Missing required Tier 3 file: {required}"

    cfg_text = streamlit_cfg.read_text(encoding="utf-8")
    assert 'base = "dark"' in cfg_text
    assert "headless = true" in cfg_text

    docker_text = dockerfile.read_text(encoding="utf-8")
    assert "HEALTHCHECK" in docker_text
    assert "USER appuser" in docker_text
    assert "run_full_evaluation.py --strict-all-models" in docker_text

    entry_text = cloud_entry.read_text(encoding="utf-8")
    assert "ITS_AUTO_BOOTSTRAP_DEMO" in entry_text

    ci_text = ci_workflow.read_text(encoding="utf-8")
    # Branch protection strictly depends on the verify-contracts job ID.
    assert "verify-contracts:" in ci_text
    assert "ruff check" in ci_text
    assert "ruff format --check" in ci_text
    assert "mypy" in ci_text
    assert "--cov=src" in ci_text
    assert "run_full_evaluation.py --strict-all-models" in ci_text


def test_infer_data_source_isolates_from_global_raw_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D-03: Custom processed_dir != PROCESSED_DATA_DIR must not inspect global RAW_DATA_DIR XMLs."""
    import src.tv5_eval_dashboard.manifest as manifest_mod

    global_raw = tmp_path / "global_raw"
    global_raw.mkdir()
    (global_raw / "e1_S00.xml").write_text("<detector/>", encoding="utf-8")
    monkeypatch.setattr(manifest_mod, "RAW_DATA_DIR", global_raw)

    isolated_proc = tmp_path / "isolated" / "processed"
    isolated_proc.mkdir(parents=True)
    mock_df = pd.DataFrame([{"scenario_id": "vn_standard_medium_acc2"}])

    res_isolated = infer_data_source(mock_df, isolated_proc)
    assert res_isolated["source_type"] == "mock"

    monkeypatch.setattr(manifest_mod, "PROCESSED_DATA_DIR", isolated_proc)
    res_default_dir = infer_data_source(mock_df, isolated_proc)
    assert res_default_dir["source_type"] == "sumo_real"


def test_html_renderers_escape_xss_characters() -> None:
    """D-07: HTML renderers escape <script>, &, and double quotes cleanly."""
    from src.tv5_eval_dashboard.theme import (
        render_advisory_vsl_cards_html,
        render_alarm_console_html,
        render_parallel_compare_cards_html,
    )

    payload = '<script>alert("xss")</script>&"'
    escaped_payload = "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;&amp;&quot;"

    badge_html = render_data_health_badge_html(
        {
            "source_type": "mock",
            "contract_passed": True,
            "checked_count": 8,
            "passed_count": 8,
            "manifest_present": True,
            "manifest_in_sync": True,
            "manifest_git_sha": payload,
            "scenario_count": 3,
            "model_count": 5,
        }
    )
    assert "<script>" not in badge_html
    assert escaped_payload in badge_html

    events_df = pd.DataFrame(
        [
            {
                "timestamp": 120,
                "time_str": f"02:00 {payload}",
                "severity": payload,
                "location": f"P00 {payload}",
                "message": f"Incident {payload}",
            }
        ]
    )
    console_html = render_alarm_console_html(events_df, current_ts=120)
    assert "<script>" not in console_html
    assert escaped_payload in console_html

    advisory_html = render_advisory_vsl_cards_html(60.0, 100.0, 2, 0)
    assert "<script>" not in advisory_html
    assert "PHÁT HIỆN SỰ CỐ (2 chu kỳ)" in advisory_html
    assert "KHÔNG PHÁT HIỆN SỰ CỐ" in advisory_html

    parallel_html = render_parallel_compare_cards_html(
        {
            "timestamp": 120,
            "agreement": "BOTH_ALARM",
            "alarms_a_count": 1,
            "alarms_b_count": 1,
            "score_a_max": 0.9,
            "score_b_max": 0.85,
            "pairs_a": payload,
            "pairs_b": payload,
            "gt_incident_active": 1,
            "gt_wave_active": 0,
        },
        label_a=payload,
        label_b=payload,
    )
    assert "<script>" not in parallel_html
    assert escaped_payload in parallel_html


def test_load_datasets_returns_none_on_corrupt_csv(tmp_path: Path) -> None:
    """D-08c: load_datasets returns None on UnicodeDecodeError and ParserError without crashing."""
    from src.tv5_eval_dashboard.data_loader import load_datasets

    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    run_demo(processed_dir=proc_dir, output_dir=out_dir, duration_s=600)

    sensor_path = proc_dir / "sensor_data.csv"
    sensor_path.write_bytes(b"\xff\xfe\x00corrupt_non_utf8")
    assert load_datasets(proc_dir, out_dir) is None

    proc_dir_2 = tmp_path / "processed_parser"
    out_dir_2 = tmp_path / "outputs_parser"
    run_demo(processed_dir=proc_dir_2, output_dir=out_dir_2, duration_s=600)
    (proc_dir_2 / "sensor_data.csv").write_text("col1,col2\n1,2\n3,4,5\n", encoding="utf-8")
    assert load_datasets(proc_dir_2, out_dir_2) is None
