"""Pruebas de integración del grafo real; el LLM es simulado y no consume API."""
import json
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

import pytest
from pydantic import PrivateAttr
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from laboratorio_contratos.demo import DemoModel
from laboratorio_contratos.documents import load_document
from laboratorio_contratos.harness import build_agent, load_memory, run_case, save_memory
from laboratorio_contratos.models import Settings, make_model
from laboratorio_contratos.telemetry import Trace


@pytest.fixture
def data_dir():
    # mkdir normal también funciona en hosts Windows con ACL heredadas especiales.
    base = Path(os.getenv("LAB_TEST_TMP", tempfile.gettempdir())).resolve()
    directory = base / ("harness-test-" + uuid4().hex)
    directory.mkdir(parents=True)
    yield directory
    shutil.rmtree(directory)


@pytest.fixture
def document():
    return load_document("contrato.txt", "Pago a treinta días. Responsabilidad ilimitada.".encode())


class InspectableDemo(DemoModel):
    _offered: set[str] = PrivateAttr(default_factory=set)
    _summaries: int = PrivateAttr(default=0)

    def bind_tools(self, tools, **kwargs):
        self._offered.update(t.name for t in tools)
        return self

    def _generate(self, messages, **kwargs):
        if len(messages) == 1 and str(messages[0].content).startswith("<role>\nContext Extraction Assistant"):
            self._summaries += 1
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Resumen de prueba del historial anterior."))])
        return super()._generate(messages, **kwargs)


def events(result):
    return [json.loads(line) for line in (Path(result["run_dir"]) / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def test_real_graph_plans_uses_tools_and_saves_notebook(document, data_dir):
    model = InspectableDemo()
    result = run_case(document, Settings(), "Analiza el contrato", data_dir, model_override=model)
    assert result["status"] == "completed"
    assert result["checks"]["read_ids_this_turn"] == ["D001"]
    assert result["todos"] and all(t["status"] == "completed" for t in result["todos"])
    assert "/nota_demo.txt" in result["notebook"]
    assert {"write_todos", "leer_fragmento", "read_file", "write_file"} <= model._offered
    assert not {"task", "execute"} & model._offered
    assert (data_dir / "cases" / result["case_id"] / "state.sqlite").is_file()
    assert result["metrics"]["tool_calls"] > 0 and result["metrics"]["model_calls"] > 1
    assert result["metrics"]["input_tokens"] is None  # No inventar uso del simulador.
    assert events(result)[-1]["event"] == "run_end"


def test_continuation_persists_and_new_case_is_isolated(document, data_dir):
    save_memory(data_dir, "Prefiero informes concisos.")
    first = run_case(document, Settings(), "Analizar", data_dir)
    second = run_case(document, Settings(), "Continuar", data_dir, case_id=first["case_id"])
    fresh = run_case(document, Settings(), "Analizar de nuevo", data_dir)
    assert first["case_id"] == second["case_id"] != fresh["case_id"]
    assert first["run_id"] != second["run_id"]
    saved = next(e for e in events(second) if e["event"] == "state_saved")
    empty = next(e for e in events(fresh) if e["event"] == "state_saved")
    assert saved["previous_notebook_files"] > 0 and empty["previous_notebook_files"] == 0
    assert second["memory"]["preferences"] == load_memory(data_dir)["preferences"]
    assert load_memory(data_dir)["revision"] == 1  # El agente no modifica memoria global.


def test_continuation_rejects_different_document_or_model(document, data_dir):
    result = run_case(document, Settings(), "Analizar", data_dir)
    other = load_document("otro.txt", b"Un contrato distinto")
    with pytest.raises(ValueError, match="mismo documento"):
        run_case(other, Settings(), "Continuar", data_dir, case_id=result["case_id"])
    with pytest.raises(ValueError, match="configuración"):
        run_case(document, Settings(model="otro"), "Continuar", data_dir, case_id=result["case_id"])
    with pytest.raises(ValueError, match="Identificador"):
        run_case(document, Settings(), "Continuar", data_dir, case_id="../otro")


@pytest.mark.parametrize("settings", [Settings(max_calls=1), Settings(max_tools=1)])
def test_limits_stop_and_preserve_audit(document, data_dir, settings):
    result = run_case(document, settings, "Analizar", data_dir)
    assert result["status"] == "limited"
    assert "Limit" in result["error_type"]
    assert any(e["event"] == "stopped" for e in events(result))
    assert (Path(result["run_dir"]) / "result.json").is_file()
    assert result["metrics"]["model_calls"] <= settings.max_calls
    assert result["metrics"]["tool_calls"] <= settings.max_tools


def test_invented_evidence_is_flagged_incomplete(document, data_dir):
    class BadCitationDemo(DemoModel):
        def _generate(self, messages, **kwargs):
            response = super()._generate(messages, **kwargs)
            if not response.generations[0].message.tool_calls:
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Supuesto riesgo [D999]."))])
            return response

    result = run_case(document, Settings(), "Analizar", data_dir, model_override=BadCitationDemo())
    assert result["status"] == "incomplete"
    assert result["checks"]["invalid_ids"] == ["D999"]


def test_summary_uses_same_model_and_is_counted(document, data_dir):
    settings = Settings(summary_tokens=1000)
    model = InspectableDemo()
    trace = Trace(data_dir / "summary-events.jsonl", settings)
    agent = build_agent(model, document, settings, InMemorySaver())
    history = []
    for _ in range(6):
        history.extend([HumanMessage(content="Antecedente " * 180), AIMessage(content="Respuesta anterior " * 100)])
    history.append(HumanMessage(content="Analiza el contrato ahora."))
    state = agent.invoke({"messages": history}, {"configurable": {"thread_id": "summary-test"}, "callbacks": [trace]})
    assert model._summaries > 0
    assert trace.metrics()["model_calls"] >= 6 + model._summaries
    assert len(state["messages"]) < len(history) + 11
    assert state["todos"][-1]["status"] == "completed"


def test_provider_adapters_construct_without_network(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")
    for provider, model_id, class_name in [
        ("openai", "test-model", "ChatOpenAI"),
        ("anthropic", "test-model", "ChatAnthropic"),
        ("ollama", "test-model", "ChatOllama"),
    ]:
        model = make_model(Settings(provider=provider, model=model_id))
        assert type(model).__name__ == class_name
        assert callable(model.bind_tools)
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        make_model(Settings(provider="openai", model="test-model"))
