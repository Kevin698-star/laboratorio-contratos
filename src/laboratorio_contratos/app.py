"""Interfaz local. El trabajo del agente está en harness.py, no en la pantalla."""
import io
import json
import os
from importlib.resources import files
from pathlib import Path
from zipfile import ZipFile

import streamlit as st
from dotenv import load_dotenv
from laboratorio_contratos.documents import load_document
from laboratorio_contratos.harness import comparison_csv, load_memory, run_case, save_memory
from laboratorio_contratos.models import Settings

load_dotenv(Path.cwd() / ".env", override=False)
DATA = Path(os.getenv("LAB_DATA_DIR", "datos_laboratorio"))
st.set_page_config(page_title="Laboratorio de contratos", page_icon="⚖️", layout="wide")
st.title("Laboratorio de un agente · Contratos")
st.caption("Modelo → plan → herramientas → observaciones → memoria → informe revisable")
st.info("Uso docente: el análisis es preliminar y requiere revisión humana. Usa contratos públicos, ficticios o anonimizados.")

with st.sidebar:
    st.header("Experimento")
    provider = st.selectbox("Cerebro", ["demo", "openai", "anthropic", "ollama"])
    model_id = st.text_input("Identificador exacto del modelo", value="simulado" if provider == "demo" else "",
                             help="Copia un ID disponible en tu proveedor; en Ollama debe estar descargado y admitir herramientas.")
    jurisdiction = st.text_input("País / jurisdicción", "Sin especificar")
    web = st.checkbox("Habilitar búsqueda pública con Tavily", value=False, disabled=provider == "demo")
    domains = st.text_input("Dominios de búsqueda, separados por comas", "", disabled=not web)
    with st.expander("Límites y contexto"):
        max_calls = st.number_input("Llamadas totales al modelo", 1, 40, 16)
        max_tools = st.number_input("Operaciones de herramientas", 1, 80, 32)
        seconds = st.number_input("Plazo entre operaciones (s)", 10, 900, 180)
        summary = st.number_input("Umbral de resumen (tokens aprox.)", 1000, 24000, 6000, step=500)
        use_temp = st.checkbox("Fijar temperatura (si el modelo la admite)")
        temperature = st.slider("Temperatura", 0.0, 1.0, 0.0, disabled=not use_temp)
    st.caption("Claves en .env: OPENAI_API_KEY, ANTHROPIC_API_KEY, TAVILY_API_KEY. Nunca se incluyen en exportaciones.")
    if provider == "demo":
        st.warning("DEMO: respuestas programadas; no es un LLM ni analiza riesgos legales.")
    elif provider != "ollama":
        st.caption("Los fragmentos recuperados y las preferencias se envían al proveedor elegido.")
    settings = Settings(provider, model_id, jurisdiction, web, tuple(d.strip() for d in domains.split(",") if d.strip()),
                        int(max_calls), int(max_tools), int(seconds), int(summary), temperature if use_temp else None)

analyze_tab, memory_tab, compare_tab = st.tabs(["Analizar y observar", "Memoria", "Comparar y exportar"])
with analyze_tab:
    upload = st.file_uploader("Contrato PDF con texto, TXT o MD · hasta 5 MiB", type=["pdf", "txt", "md"])
    use_example = st.checkbox("Usar contrato ficticio incluido", value=upload is None)
    document = None
    try:
        if use_example:
            content = files("laboratorio_contratos").joinpath("data/contrato_ficticio.txt").read_bytes()
            document = load_document("contrato_ficticio.txt", content)
        elif upload is not None:
            document = load_document(upload.name, upload.getvalue())
    except ValueError as exc:
        st.error(str(exc))
    if document:
        st.caption(f"{document.name} · {len(document.chunks)} fragmentos · SHA-256: {document.sha256[:16]}…")
        for warning in document.warnings:
            st.warning(warning)
        with st.expander("Evidencia original y localización"):
            fragment = st.selectbox("Fragmento", document.chunks, format_func=lambda c: f"{c['id']} · página/bloque {c['page']}")
            st.code(fragment["text"], language=None)
    question = st.text_area("Encargo", "Analiza las obligaciones, riesgos, ambigüedades y omisiones; propone mejoras justificadas con citas.")
    continue_id = st.text_input("ID de caso para continuar (vacío = experimento independiente)",
                                help="Usa un caso terminado con el mismo documento y configuración; conserva historial, plan y cuaderno.")
    status_box, live_plan, live_events = st.empty(), st.empty(), st.empty()
    if st.button("Ejecutar agente", type="primary", disabled=document is None):
        try:
            def update(state, events):
                status_box.info("En ejecución; se actualiza tras cada paso del grafo.")
                live_plan.json(state.get("todos", []), expanded=True)
                live_events.dataframe([{k: e.get(k) for k in ("elapsed_s", "event", "name", "status")}
                                       for e in events[-12:]], hide_index=True)
            with st.spinner("El modelo propone; el harness ejecuta y registra…"):
                st.session_state["result"] = run_case(document, settings, question, DATA,
                                                       continue_id.strip() or None, on_update=update)
            status_box.empty()
        except ValueError as exc:
            st.error(str(exc))
    if "result" in st.session_state:
        r = st.session_state["result"]
        st.subheader(f"Resultado · {r['settings']['provider']} / {r['settings']['model']}")
        st.caption(f"Caso: {r['case_id']} · Ejecución: {r['run_id']} · Estado: {r['status']}")
        st.markdown(r["report"])  # HTML arbitrario deshabilitado.
        cols = st.columns(4)
        for col, key in zip(cols, ["latency_s", "model_calls", "tool_calls", "input_tokens"]):
            col.metric(key, r["metrics"][key] if r["metrics"][key] is not None else "No informado")
        with st.expander("Plan final, métricas y controles"):
            st.json({"todos": r["todos"], "metrics": r["metrics"], "checks": r["checks"]})
        st.download_button("Descargar informe", r["report"], "informe.md", "text/markdown")
        st.download_button("Descargar resultado y configuración", json.dumps(r, ensure_ascii=False, indent=2),
                           "resultado.json", "application/json")

with memory_tab:
    st.write("El cuaderno y los checkpoints pertenecen al caso. Las preferencias siguientes se recuperan en casos nuevos y sólo las modifica la persona.")
    mem = load_memory(DATA)
    preferences = st.text_area("Preferencias revisadas (no pegar contratos ni secretos)", mem["preferences"], max_chars=2000)
    if st.button("Guardar o reemplazar memoria global"):
        save_memory(DATA, preferences)
        st.success("Memoria actualizada. Se aplicará al siguiente turno.")
    if st.button("Vaciar memoria global"):
        save_memory(DATA, "")
        st.rerun()
    st.caption(f"Revisión {mem['revision']}. Cambiar o vaciar memoria no borra las copias de ejecuciones anteriores.")
    if "result" in st.session_state:
        st.json(st.session_state["result"]["notebook"])

with compare_tab:
    st.write("Para comparar modelos usa casos nuevos, igual contrato, encargo, memoria, acceso web y límites. Repite y evalúa las citas manualmente.")
    csv_text = comparison_csv(DATA)
    st.download_button("Descargar métricas de todas las ejecuciones", csv_text, "metricas.csv", "text/csv")
    results = sorted((DATA / "runs").glob("*/result.json"))
    if results:
        chosen = st.selectbox("Ejecución guardada", results, format_func=lambda p: p.parent.name)
        saved = json.loads(chosen.read_text(encoding="utf-8"))
        st.json({"settings": saved["settings"], "status": saved["status"], "metrics": saved["metrics"], "checks": saved["checks"]})
        buf = io.BytesIO()
        with ZipFile(buf, "w") as archive:
            for name in ("result.json", "input.json", "events.jsonl", "report.md"):
                archive.write(chosen.parent / name, name)
            archive.write(DATA / "cases" / saved["case_id"] / "document.json", "document.json")
        st.download_button("Exportar evidencia del experimento (incluye contrato)", buf.getvalue(), "experimento.zip", "application/zip")
    st.caption(f"Datos locales: {DATA.resolve()}. No hay trazas remotas. Para eliminar datos, cierra la app y borra esa carpeta y sus exportaciones.")
