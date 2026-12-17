"""Callbacks: actividad observable y presupuesto total (incluye resúmenes)."""
import json
import threading
import time
from datetime import datetime, timezone
from langchain_core.callbacks import BaseCallbackHandler


class BudgetExceeded(RuntimeError):
    pass


class Trace(BaseCallbackHandler):
    raise_error = True  # Un presupuesto agotado debe detener, no sólo advertir.

    def __init__(self, path, settings, on_event=None):
        self.path, self.settings, self.on_event = path, settings, on_event
        self.started = time.perf_counter()
        self.calls = self.tools = self.errors = 0
        self.input_tokens = self.output_tokens = self.usage_calls = 0
        self.lock = threading.RLock()
        self.events = []

    def emit(self, kind, **data):
        with self.lock:
            event = {"time": datetime.now(timezone.utc).isoformat(),
                     "elapsed_s": round(time.perf_counter() - self.started, 3), "event": kind, **data}
            self.events.append(event)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            # La UI se actualiza desde el hilo principal al recibir eventos del grafo.
            if self.on_event:
                self.on_event(event)

    def guard(self):
        if time.perf_counter() - self.started >= self.settings.max_seconds:
            raise BudgetExceeded("Plazo agotado entre operaciones.")

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        with self.lock:
            self.guard()
            if self.calls >= self.settings.max_calls:
                raise BudgetExceeded("Presupuesto total de llamadas agotado (incluye resúmenes).")
            self.calls += 1
            self.emit("model_start", id=str(run_id), messages=len(messages[0]),
                      node=kwargs.get("metadata", {}).get("langgraph_node", "model"),
                      input_chars=sum(len(str(m.content)) for m in messages[0]))

    def on_llm_end(self, response, *, run_id, **kwargs):
        message = response.generations[0][0].message
        usage = getattr(message, "usage_metadata", None)
        with self.lock:
            if usage:
                self.usage_calls += 1
                self.input_tokens += usage.get("input_tokens", 0)
                self.output_tokens += usage.get("output_tokens", 0)
            self.emit("model_end", id=str(run_id), usage=usage,
                      actual_model=message.response_metadata.get("model_name", message.response_metadata.get("model")),
                      tool_names=[c["name"] for c in getattr(message, "tool_calls", [])])

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        with self.lock:
            self.guard()
            self.tools += 1
            self.emit("tool_start", id=str(run_id), name=serialized.get("name"), arguments=input_str[:6000])

    def on_tool_end(self, output, *, run_id, **kwargs):
        status = getattr(output, "status", "success")
        content = str(getattr(output, "content", output))
        # Un campo error dentro del texto contractual no equivale a un fallo.
        try:
            payload = json.loads(content)
        except (ValueError, TypeError):
            payload = None
        if isinstance(payload, dict) and payload.get("error"):
            status = "error"
        if status == "error":
            with self.lock:
                self.errors += 1
        evidence_ids = []
        def collect(value):
            if isinstance(value, dict):
                if "id" in value and "text" in value:
                    evidence_ids.append(value["id"])
                for child in value.values():
                    collect(child)
            elif isinstance(value, list):
                for child in value:
                    collect(child)
        collect(payload)
        self.emit("tool_end", id=str(run_id), status=status, result=content[:6000], evidence_ids=evidence_ids,
                  truncated=len(content) > 6000)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self.errors += 1
        self.emit("tool_error", id=str(run_id), error_type=type(error).__name__)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.errors += 1
        self.emit("model_error", id=str(run_id), error_type=type(error).__name__)

    def metrics(self):
        return {"latency_s": round(time.perf_counter() - self.started, 3),
                "model_calls": self.calls, "tool_calls": self.tools, "errors": self.errors,
                "input_tokens": self.input_tokens if self.usage_calls else None,
                "output_tokens": self.output_tokens if self.usage_calls else None,
                "usage_complete": self.usage_calls == self.calls and self.calls > 0}
