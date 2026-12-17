"""Entrada instalable para interfaz, ejecución reproducible y exportación CSV."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from dotenv import load_dotenv


def ui():
    path = Path(__file__).with_name("app.py")
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(path),
                                     "--server.address=127.0.0.1", "--browser.gatherUsageStats=false"]))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    load_dotenv(Path.cwd() / ".env", override=False)
    parser = argparse.ArgumentParser(description="Laboratorio de un agente de contratos")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ui", help="Interfaz local")
    analyze = sub.add_parser("analizar", help="Ejecutar un caso (demo por defecto)")
    analyze.add_argument("file", type=Path)
    analyze.add_argument("--provider", choices=["demo", "openai", "anthropic", "ollama"], default="demo")
    analyze.add_argument("--model", default="simulado")
    analyze.add_argument("--jurisdiction", default="Sin especificar")
    analyze.add_argument("--question", default="Analiza riesgos, obligaciones, omisiones y mejoras con citas verificables.")
    analyze.add_argument("--case-id", help="Continuar un caso terminado con igual configuración")
    analyze.add_argument("--web", action="store_true")
    analyze.add_argument("--domains", default="", help="Dominios sin esquema, separados por comas")
    analyze.add_argument("--max-calls", type=int, default=16)
    analyze.add_argument("--max-tools", type=int, default=32)
    analyze.add_argument("--max-seconds", type=int, default=180)
    analyze.add_argument("--summary-tokens", type=int, default=6000)
    analyze.add_argument("--temperature", type=float)
    for command in (analyze, sub.add_parser("comparar", help="Exportar métricas CSV por stdout")):
        command.add_argument("--data-dir", type=Path, default=Path(os.getenv("LAB_DATA_DIR", "datos_laboratorio")))
    args = parser.parse_args()
    if args.command == "ui":
        ui()
    from laboratorio_contratos.harness import comparison_csv, run_case
    if args.command == "comparar":
        print(comparison_csv(args.data_dir), end="")
        return
    from laboratorio_contratos.documents import load_document
    from laboratorio_contratos.models import Settings
    try:
        document = load_document(args.file.name, args.file.read_bytes())
        settings = Settings(args.provider, args.model, args.jurisdiction, args.web,
                            tuple(d.strip() for d in args.domains.split(",") if d.strip()),
                            args.max_calls, args.max_tools, args.max_seconds, args.summary_tokens, args.temperature)
        result = run_case(document, settings, args.question, args.data_dir, args.case_id)
        print(result["report"])
        print(f"\nEstado: {result['status']} | Caso: {result['case_id']}\nEvidencia: {result['run_dir']}")
        raise SystemExit(0 if result["status"] == "completed" else 2)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
