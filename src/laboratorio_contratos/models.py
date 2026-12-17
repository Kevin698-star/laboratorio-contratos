"""Selección explícita del cerebro. Ningún fallback cambia el modelo evaluado."""
import os
from dataclasses import asdict, dataclass


@dataclass
class Settings:
    provider: str = "demo"
    model: str = "simulado"
    jurisdiction: str = "Sin especificar"
    web: bool = False
    domains: tuple[str, ...] = ()
    max_calls: int = 16
    max_tools: int = 32
    max_seconds: int = 180
    summary_tokens: int = 6000
    temperature: float | None = None

    def as_dict(self):
        return asdict(self)

    def validate(self):
        if self.provider not in {"openai", "anthropic", "ollama", "demo"}:
            raise ValueError("Proveedor no admitido.")
        if not self.model.strip() or len(self.model) > 160:
            raise ValueError("Especifica un identificador de modelo válido.")
        if not 1 <= self.max_calls <= 40 or not 1 <= self.max_tools <= 80:
            raise ValueError("Límites: 1–40 llamadas y 1–80 herramientas.")
        if not 10 <= self.max_seconds <= 900 or not 1000 <= self.summary_tokens <= 24000:
            raise ValueError("Tiempo 10–900 s; resumen 1000–24000 tokens aproximados.")
        if self.temperature is not None and not 0 <= self.temperature <= 1:
            raise ValueError("Temperatura fuera de 0–1.")


def make_model(settings: Settings):
    settings.validate()
    if settings.provider == "demo":
        from laboratorio_contratos.demo import DemoModel
        return DemoModel()
    key = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}.get(settings.provider)
    if key and not os.getenv(key):
        raise ValueError(f"Falta {key} en .env o en el entorno.")
    common = {"model": settings.model}
    if settings.temperature is not None:
        common["temperature"] = settings.temperature
    request_timeout = min(max(settings.max_seconds, 60), 300)
    if settings.provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(**common, timeout=request_timeout, max_retries=0, max_completion_tokens=3000)
    if settings.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(**common, timeout=request_timeout, max_retries=0, max_tokens=3000)
    from langchain_ollama import ChatOllama
    return ChatOllama(**common, base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
                      num_ctx=16384, num_predict=3000, client_kwargs={"timeout": request_timeout})
