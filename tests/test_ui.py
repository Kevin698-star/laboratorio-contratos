"""La interfaz completa usa el mismo harness: comprobación sin navegador ni API."""
from pathlib import Path
from streamlit.testing.v1 import AppTest
import laboratorio_contratos


def test_interface_runs_demo_and_exposes_evidence(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_DATA_DIR", str(tmp_path / "ui-data"))
    app_file = Path(laboratorio_contratos.__file__).with_name("app.py")
    app = AppTest.from_file(str(app_file), default_timeout=30).run()
    assert not app.exception
    next(b for b in app.button if b.label == "Ejecutar agente").click().run()
    assert not app.exception
    result = app.session_state["result"]
    assert result["status"] == "completed"
    assert result["metrics"]["tool_calls"] == 5
    assert any("DEMOSTRACIÓN SIN LLM" in item.value for item in app.markdown)
    assert len(list((tmp_path / "ui-data" / "runs").glob("*/events.jsonl"))) == 1
