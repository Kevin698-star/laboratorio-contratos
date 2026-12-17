"""Experimento repetible. Ejecutarlo con modelos remotos consume su API.

No hay fallback; cada repetición crea un caso nuevo con memoria vacía y web apagada.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from dotenv import load_dotenv
from laboratorio_contratos.documents import load_document
from laboratorio_contratos.harness import comparison_csv, run_case
from laboratorio_contratos.models import Settings

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("file", type=Path)
parser.add_argument("--a", required=True, help="proveedor:modelo")
parser.add_argument("--b", required=True, help="proveedor:modelo")
parser.add_argument("--repetitions", type=int, default=3)
parser.add_argument("--jurisdiction", required=True)
args = parser.parse_args()
if not 1 <= args.repetitions <= 10:
    parser.error("Repeticiones permitidas: 1 a 10.")
load_dotenv(Path.cwd() / ".env", override=False)
document = load_document(args.file.name, args.file.read_bytes())
configs = []
for label in (args.a, args.b):
    if ":" not in label:
        parser.error("Usa proveedor:modelo.")
    provider, model = label.split(":", 1)  # Conserva etiquetas Ollama como modelo:8b.
    settings = Settings(provider=provider, model=model, jurisdiction=args.jurisdiction)
    settings.validate()
    configs.append(settings)
folder = Path("experimentos") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
question = "Analiza riesgos, obligaciones, omisiones y mejoras con citas verificables."
for repetition in range(args.repetitions):
    for config in configs[::1 if repetition % 2 == 0 else -1]:
        result = run_case(document, config, question, folder)
        print(f"{repetition + 1} | {config.provider}:{config.model} | {result['status']} | {result['run_id']}")
(folder / "metricas.csv").write_text(comparison_csv(folder), encoding="utf-8-sig")
print(f"Revisa evidencias y calidad humana en: {folder.resolve()}")
