from __future__ import annotations

import json
from pathlib import Path

import pytest

from gui.pivot_shift_workflow import (
    PivotShiftResult,
    load_pivot_shift_inputs,
)
from tests.test_issue144_145_146_147 import ISSUE145_MECHANISM

REPO_ROOT = Path(__file__).parent.parent
APP_FILE = REPO_ROOT / "gui" / "app.py"
EXAMPLES_DIR = REPO_ROOT / "examples"
UNBRAKED = (EXAMPLES_DIR / "target_curve_unbraked.csv").read_text(encoding="utf-8")
BRAKED = (EXAMPLES_DIR / "target_curve_braked.csv").read_text(encoding="utf-8")


def _result(inputs, marker: str) -> PivotShiftResult:
    angle = 0.12 if marker == "old" else 1.23
    return PivotShiftResult(
        best_score=1.0,
        stop_reason="stopped_by_user",
        generations=1,
        fitness_history=(1.0,),
        best_values={"lever.1.angle": angle},
        input_angles_deg=(0.0,),
        unbraked_target_deg=(0.0,),
        unbraked_actual_deg=(0.0,),
        braked_target_deg=(0.0,),
        braked_actual_deg=(0.0,),
        braked_buildable=True,
        optimized_definition=inputs.definition,
        mechanism_csv=f"{marker}-mechanism-csv",
        html=f"<html><body>{marker}</body></html>",
    )


def test_downloads_use_result_saved_by_stopped_run(monkeypatch):
    streamlit = pytest.importorskip("streamlit")
    from streamlit.runtime.scriptrunner import StopException
    from streamlit.testing.v1 import AppTest

    import gui.pivot_shift_workflow as pivot_workflow

    inputs = load_pivot_shift_inputs(
        ISSUE145_MECHANISM,
        UNBRAKED,
        BRAKED,
    )
    old_result = _result(inputs, "old")
    new_result = _result(inputs, "new")
    downloads = []

    def capture_download(label, data, file_name=None, **kwargs):
        downloads.append(
            {
                "label": label,
                "data": data() if callable(data) else data,
                "file_name": file_name,
            }
        )
        return False

    def run_optimization(*args, **kwargs):
        return new_result

    def stop_rerun():
        raise StopException()

    class Upload:
        def __init__(self, content):
            self.content = content

        def getvalue(self):
            return self.content

    uploads = {
        "mechanism": ISSUE145_MECHANISM.encode("utf-8"),
        "target": UNBRAKED.encode("utf-8"),
        "target_braked": BRAKED.encode("utf-8"),
    }

    def fake_uploader(label, key=None, **kwargs):
        return Upload(uploads[key])

    monkeypatch.setattr(
        streamlit,
        "download_button",
        capture_download,
    )
    monkeypatch.setattr(
        streamlit,
        "file_uploader",
        fake_uploader,
    )
    monkeypatch.setattr(
        streamlit,
        "data_editor",
        lambda data, *args, **kwargs: data,
    )
    monkeypatch.setattr(
        streamlit,
        "iframe",
        lambda *args, **kwargs: None,
        raising=False,
    )
    monkeypatch.setattr(
        streamlit,
        "segmented_control",
        lambda label, options, default=None, **kwargs: default,
        raising=False,
    )
    monkeypatch.setattr(
        pivot_workflow,
        "run_pivot_shift_optimization",
        run_optimization,
    )

    app = AppTest.from_file(
        str(APP_FILE),
        default_timeout=30,
    )
    app.run()
    assert not app.exception
    app.session_state["pivot_shift_result"] = old_result
    app.run()
    assert not app.exception
    downloads.clear()
    monkeypatch.setattr(streamlit, "rerun", stop_rerun)

    start = next(
        button for button in app.button if button.key == "start_optimization_button"
    )
    start.click().run()

    assert not app.exception
    assert app.session_state["pivot_shift_result"] is new_result
    assert len(downloads) == 3
    by_label = {item["label"]: item for item in downloads}
    assert by_label["Ergebnis-HTML herunterladen"]["data"] == new_result.html
    assert (
        by_label["Optimierte Mechanik herunterladen (CSV)"]["data"]
        == new_result.mechanism_csv
    )
    debug = json.loads(by_label["Debug-Datei herunterladen (JSON)"]["data"])
    assert debug["result"]["best_values"]["lever.1.angle"] == 1.23
    assert debug["result"]["best_values"]["lever.1.angle_deg"] == pytest.approx(
        70.47380880109125
    )
    assert debug["optimized_mechanism_csv"] == new_result.mechanism_csv
