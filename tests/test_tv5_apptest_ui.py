"""End-to-end Streamlit AppTest UI verification suite (Tier 3A)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from scripts.run_full_evaluation import run_full_evaluation
from scripts.run_pipeline_demo import main as run_demo
from src.common.config import PROJECT_ROOT

APP_PATH = str(PROJECT_ROOT / "src" / "tv5_eval_dashboard" / "app.py")


@pytest.fixture(scope="module")
def demo_artifacts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Generate a compact verified dataset + manifest once for UI AppTest runs."""
    base_dir = tmp_path_factory.mktemp("its_apptest_data")
    processed_dir = base_dir / "processed"
    output_dir = base_dir / "outputs"
    run_demo(processed_dir=processed_dir, output_dir=output_dir, duration_s=900)
    run_full_evaluation(processed_dir=processed_dir, output_dir=output_dir, strict_all_models=True)
    return processed_dir, output_dir


def test_apptest_empty_data_shows_warning_and_bootstrap_button(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When data dirs are empty and auto-bootstrap is off, show warning and 1-click button."""
    monkeypatch.setenv("ITS_PROCESSED_DIR", str(tmp_path / "empty_processed"))
    monkeypatch.setenv("ITS_OUTPUT_DIR", str(tmp_path / "empty_outputs"))
    monkeypatch.delenv("ITS_AUTO_BOOTSTRAP_DEMO", raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.warning) >= 1
    bootstrap_btn = at.button(key="bootstrap_demo_btn")
    assert bootstrap_btn is not None


def test_apptest_full_4_tabs_sidebar_and_data_health_badge(
    demo_artifacts: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dashboard renders all 4 tabs, Data Health badge, and reacts to sidebar switches cleanly."""
    processed_dir, output_dir = demo_artifacts
    monkeypatch.setenv("ITS_PROCESSED_DIR", str(processed_dir))
    monkeypatch.setenv("ITS_OUTPUT_DIR", str(output_dir))
    monkeypatch.delenv("ITS_AUTO_BOOTSTRAP_DEMO", raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    assert not at.exception
    assert len(at.tabs) == 4
    assert len(at.metric) >= 4

    sidebar_html = "\n".join(el.value for el in at.sidebar.markdown)
    assert "MOCK DATA (DEMO)" in sidebar_html
    assert "CONTRACT PASS" in sidebar_html
    assert "MANIFEST SYNCED" in sidebar_html

    # Switch scenario and AID model via sidebar selectboxes.
    assert len(at.sidebar.selectbox) >= 2
    model_box = at.sidebar.selectbox[1]
    if "mlp" in model_box.options:
        model_box.select("mlp").run()
        assert not at.exception

    scenario_box = at.sidebar.selectbox[0]
    if len(scenario_box.options) > 1:
        other_scn = [s for s in scenario_box.options if s != scenario_box.value][0]
        scenario_box.select(other_scn).run()
        assert not at.exception


def test_apptest_auto_bootstrap_from_empty_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ITS_AUTO_BOOTSTRAP_DEMO=1, empty dirs auto-generate data + manifest and render UI."""
    processed_dir = tmp_path / "boot_processed"
    output_dir = tmp_path / "boot_outputs"
    monkeypatch.setenv("ITS_PROCESSED_DIR", str(processed_dir))
    monkeypatch.setenv("ITS_OUTPUT_DIR", str(output_dir))
    monkeypatch.setenv("ITS_AUTO_BOOTSTRAP_DEMO", "1")

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()

    assert not at.exception
    assert len(at.tabs) == 4
    assert (processed_dir / "sensor_data.csv").is_file()
    assert (output_dir / "experiment_manifest.json").is_file()


def test_apptest_corrupt_csv_with_auto_bootstrap_shows_error_without_overwriting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D-08c: Non-empty corrupt CSV + ITS_AUTO_BOOTSTRAP_DEMO=1 renders st.error and preserves disk file."""
    processed_dir = tmp_path / "corrupt_processed"
    output_dir = tmp_path / "corrupt_outputs"
    processed_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True)

    corrupt_bytes = b"\xff\xfe\x00corrupt_csv_payload"
    sensor_path = processed_dir / "sensor_data.csv"
    sensor_path.write_bytes(corrupt_bytes)

    monkeypatch.setenv("ITS_PROCESSED_DIR", str(processed_dir))
    monkeypatch.setenv("ITS_OUTPUT_DIR", str(output_dir))
    monkeypatch.setenv("ITS_AUTO_BOOTSTRAP_DEMO", "1")

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.error) >= 1
    assert len(at.tabs) == 0
    assert sensor_path.read_bytes() == corrupt_bytes
    assert not (output_dir / "experiment_manifest.json").exists()


def test_apptest_phase4b_presentation_mode_and_vsl_filter(
    demo_artifacts: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 4B preserves strictly 4 tabs while exposing Presentation Mode and Tab 3 VSL filter."""
    processed_dir, output_dir = demo_artifacts
    monkeypatch.setenv("ITS_PROCESSED_DIR", str(processed_dir))
    monkeypatch.setenv("ITS_OUTPUT_DIR", str(output_dir))
    monkeypatch.delenv("ITS_AUTO_BOOTSTRAP_DEMO", raising=False)

    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    assert not at.exception
    assert len(at.tabs) == 4

    pres_toggle = at.sidebar.toggle(key="tv5_presentation_mode")
    pres_toggle.set_value(True).run()
    assert not at.exception
    assert len(at.tabs) == 4

    vsl_filter = at.selectbox(key="tab3_vsl_scope_filter")
    if "VN_BAD" in vsl_filter.options:
        vsl_filter.select("VN_BAD").run()
        assert not at.exception
