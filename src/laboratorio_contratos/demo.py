"""Modelo simulado para recorrer el grafo sin red. NO realiza análisis jurídico."""
from typing import Any
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class DemoModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "demo-sin-llm"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        # Cuenta únicamente los pasos posteriores a la última pregunta humana.
        last_user = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
        step = sum(isinstance(m, AIMessage) for m in messages[last_user + 1:])
        calls = [
            ("write_todos", {"todos": [{"content": "Leer evidencia y guardar una nota", "status": "in_progress"}]}),
            ("listar_fragmentos", {}),
            ("leer_fragmento", {"id": "D001"}),
            ("write_file", {"file_path": "/nota_demo.txt", "content": "SIMULACIÓN: se solicitó D001. No hay juicio jurídico."}),
            ("write_todos", {"todos": [{"content": "Leer evidencia y guardar una nota", "status": "completed"}]}),
        ]
        if step < len(calls):
            name, args = calls[step]
            message = AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"demo-{step}"}])
        else:
            message = AIMessage(content=("## DEMOSTRACIÓN SIN LLM\nSe recorrió el ciclo plan → herramienta → "
                "observación → memoria. Se solicitó el fragmento [D001].\n\nEste texto está programado; "
                "no interpreta el contrato, no evalúa riesgos y no sirve para comparar calidad de modelos."))
        return ChatResult(generations=[ChatGeneration(message=message)])
