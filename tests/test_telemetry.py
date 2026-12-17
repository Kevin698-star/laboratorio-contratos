"""No confundir texto contractual con errores ni consumo ausente con cero."""
import json
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from laboratorio_contratos.models import Settings
from laboratorio_contratos.telemetry import Trace


def test_usage_and_functional_errors_are_measured(tmp_path):
    trace = Trace(tmp_path / "events.jsonl", Settings())
    trace.on_chat_model_start({}, [[AIMessage(content="consulta")]], run_id="m1")
    message = AIMessage(content="salida", usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18})
    trace.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id="m1")
    trace.on_tool_end(ToolMessage(content=json.dumps({"id": "D001", "text": 'Contrato: "error": no es un fallo'}), tool_call_id="t1"), run_id="t1")
    assert trace.metrics()["errors"] == 0
    assert trace.events[-1]["evidence_ids"] == ["D001"]
    trace.on_tool_end(ToolMessage(content='{"error":"ID inexistente"}', tool_call_id="t2"), run_id="t2")
    assert trace.metrics()["errors"] == 1
    assert trace.events[-1]["status"] == "error"
    assert trace.metrics()["input_tokens"] == 11
    assert trace.metrics()["output_tokens"] == 7
    assert trace.metrics()["usage_complete"] is True
    trace.on_chat_model_start({}, [[AIMessage(content="otra consulta")]], run_id="m2")
    assert trace.metrics()["usage_complete"] is False
