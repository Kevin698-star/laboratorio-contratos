# Laboratorio de un agente para analizar contratos

Aplicación Python instalable para estudiar **un único agente** que planifica, usa herramientas, recupera evidencia, conserva memoria y produce un informe preliminar. Incluye interfaz local Streamlit, CLI, pruebas sin red, contrato ficticio, exportación de evidencias y una actividad evaluable de Ciencia de Datos.

**Versiones verificadas en PyPI el 9 de noviembre de 2026:** LangChain **1.4.9** y Deep Agents **0.7.34**, sin versiones preliminares. Las dependencias directas están fijadas en `pyproject.toml`; `requirements-lock.txt` registra las versiones compatibles resueltas en Python 3.12 / Windows. Fijarlas permite reproducir la evaluación; no significa que sigan siendo las últimas después de esa fecha.

## Instalar y abrir

Recomendado: Python **3.12 de 64 bits**. El proyecto admite Python 3.11–3.14, pero la validación de esta entrega se realiza en 3.12. Necesitas internet para instalar y para proveedores remotos. No necesitas claves para la demostración ni para las pruebas.

Desde la carpeta descomprimida `laboratorio_contratos`, en PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -c requirements-lock.txt ".[dev]"
Copy-Item .env.example .env
.\.venv\Scripts\contratos-ui.exe
```

En macOS/Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -c requirements-lock.txt '.[dev]'
cp .env.example .env
.venv/bin/contratos-ui
```

Abre la dirección local que muestra Streamlit, normalmente `http://127.0.0.1:8501`. El servidor se enlaza sólo a localhost. Es una app de **un usuario local**, sin autenticación ni despliegue multiusuario. Cierra el servidor con Ctrl+C. También puedes instalar el wheel incluido con `python -m pip install ruta/al/archivo.whl`; conserva el proyecto fuente para ejemplos y guía.

## Primera experiencia y modelos reales

1. Conserva `demo` y el contrato ficticio, pulsa **Ejecutar agente**. Verás plan, llamadas, resultados, cuaderno y métricas. La respuesta es programada: **no hay inferencia ni análisis jurídico**.
2. Para un LLM real, configura `.env`: `OPENAI_API_KEY` o `ANTHROPIC_API_KEY`. Selecciona proveedor y escribe un **ID de modelo disponible en tu cuenta**. Debe admitir llamadas a herramientas. No se cambia de modelo silenciosamente si falla.
3. Para Ollama, instala el servicio y descarga un modelo con soporte de herramientas siguiendo su documentación. Escribe el mismo nombre en la interfaz; `OLLAMA_BASE_URL` apunta a `http://localhost:11434`. Se configura contexto de 16384 tokens y salida hasta 3000; la capacidad efectiva depende del modelo y hardware.
4. Indica jurisdicción y encargo. Sube PDF con texto, TXT o MD UTF-8, o usa el ejemplo. Los PDF escaneados necesitan OCR externo. Los archivos cifrados se rechazan. Máximos: 5 MiB, 80 páginas, 160000 caracteres.
5. La búsqueda web es opcional y requiere `TAVILY_API_KEY`. Puedes limitar dominios, por ejemplo los portales oficiales de la jurisdicción. Con web desactivada el análisis debe reconocer que no verificó derecho vigente.
6. Revisa el informe junto al texto fuente. Exporta el ZIP de evidencia y CSV de métricas. Un `completed` significa cierre operacional, **no corrección legal**.

Las claves de servicios pueden generar cargos. La app no tiene precios inventados ni estima costes sin tarifas verificadas. La temperatura queda sin especificar por defecto para admitir modelos que no aceptan ese parámetro; puede fijarse cuando el proveedor lo soporte. Se registra la configuración solicitada, no se infieren parámetros internos del proveedor.

## Arquitectura para leer el código

```text
Persona → app.py / cli.py → harness.run_case()
                              │
                    create_agent (LangChain)
                    un modelo seleccionado
                              │
          modelo → herramienta → observación → modelo → informe
                              │
                    runtime LangGraph
          plan + mensajes + cuaderno → checkpoint SQLite
```

| Archivo | Responsabilidad concreta |
|---|---|
| `models.py` | Configuración y adaptadores OpenAI, Anthropic, Ollama; sin fallback oculto. |
| `documents.py` | Extracción local, hash SHA-256, fragmentos de 1500 caracteres y localización. |
| `tools.py` | Listar, leer y buscar cláusulas; integración opcional Tavily. |
| `harness.py` | Prompt del dominio, composición del agente, límites, memoria, ejecución y exportación. |
| `telemetry.py` | Callbacks de modelo y herramientas, eventos y presupuesto total. |
| `app.py` / `cli.py` | Dos formas de utilizar el mismo núcleo. |
| `demo.py` | Doble de prueba programado, sin LLM ni valor probatorio sobre calidad. |

**Por qué no usar `create_deep_agent` directamente:** se monta `create_agent` con middleware explícito para que cada responsabilidad sea visible y evitar el subagente general que Deep Agents puede añadir por defecto. **Sí se utiliza Deep Agents real**, mediante `FilesystemMiddleware` y `StateBackend`. No se implementa una imitación ni se necesita registrar perfiles beta. No existe herramienta `task`, shell, Python dinámico ni acceso del agente al sistema de archivos del equipo.

El harness contiene:

- **Planificación:** `TodoListMiddleware` aporta `write_todos`. El LLM propone y actualiza el plan; la app muestra el estado observado y marca ausencia de plan o tareas pendientes. La instrucción de planificar no garantiza cumplimiento.
- **Herramientas propias:** funciones decoradas con `@tool`, argumentos con esquema y límites; lectura por IDs del único documento cargado. Búsqueda léxica sencilla, sin embeddings ni vector DB.
- **Herramientas reutilizadas:** cuaderno virtual de Deep Agents y búsqueda Tavily mediante su SDK oficial. El agente decide cuándo usarlas.
- **Memoria de trabajo:** mensajes, plan y archivos virtuales del caso en SQLite. `StateBackend` no escribe rutas arbitrarias del equipo; SQLite persiste el estado.
- **Memoria entre casos:** `memory.json` contiene preferencias breves, con revisión, origen y fecha, editables sólo por la persona. Se recuperan en el siguiente turno. No se guardan conclusiones como verdad ni se reentrena el modelo.
- **Contexto:** el prompt recibe el manifiesto, no el contrato entero. Las herramientas recuperan fragmentos íntegros. El cuaderno externaliza notas; salidas extensas pueden externalizarse. `SummarizationMiddleware` resume el historial a partir de 6000 tokens aproximados y conserva seis mensajes recientes. El mismo modelo resume: es una llamada auxiliar, no otro agente. El resumen puede perder información; las fuentes originales permanecen recuperables.
- **Control:** máximos de llamadas y operaciones, límite de pasos del grafo, timeout de 60 s por llamada remota y plazo cooperativo de 180 s comprobado entre operaciones y al cerrar. El plazo **no interrumpe una petición en curso**. Los callbacks cuentan también llamadas de resumen; los proveedores no reintentan automáticamente. Presupuestos se reinician por ejecución, no por caso.
- **Observabilidad:** eventos reales, planes, argumentos, resultados, duración y uso de tokens cuando el proveedor lo informa. No se captura ni presenta cadena de pensamiento privada. El tracing remoto está deshabilitado; no hace falta LangSmith.
- **Revisión:** IDs citados existentes, fragmentos recuperados en el turno, advertencias de extracción y plan. Estas comprobaciones **no validan citas literales, inferencias ni vigencia normativa**.

## Ejecutar y comparar desde terminal

Los ejemplos siguientes suponen que activaste el entorno (`.venv\Scripts\Activate.ps1` en Windows o `source .venv/bin/activate` en Linux/macOS); también puedes usar el ejecutable de su carpeta sin activarlo.

```bash
contratos analizar examples/contrato_ficticio.txt
contratos analizar contrato.pdf --provider openai --model ID_DISPONIBLE --jurisdiction "Colombia"
contratos analizar contrato.pdf --provider anthropic --model ID_DISPONIBLE --jurisdiction "Colombia"
contratos analizar contrato.pdf --provider ollama --model MODELO_LOCAL --jurisdiction "Colombia"
contratos comparar > metricas.csv
python -m pytest -q
```

Para más opciones: `contratos analizar --help`. Por ejemplo `--web --domains dominio-oficial.gov`, `--max-calls 12`, `--max-tools 24`, `--summary-tokens 4000`, `--temperature 0`.

Cada análisis sin `--case-id` crea un caso limpio. Para continuar una ejecución terminada, reutiliza su ID, el archivo y la misma configuración, cambiando el encargo con `--question`. La memoria global puede revisarse antes de continuar y queda registrada. Si cambias modelo, contrato o límites, crea otro caso. Los casos detenidos por error o límite se conservan para inspección, pero **no se reanudan automáticamente**: crea un caso nuevo para reintentar. Evita ejecuciones simultáneas sobre el mismo caso.

## Evidencia y métricas

Para automatizar tres repeticiones por modelo con casos limpios y sin web:

```bash
python scripts/comparar_modelos.py contrato.txt --a openai:ID_A --b anthropic:ID_B --jurisdiction "Colombia" --repetitions 3
```

El script alterna el orden de los modelos y guarda cada intento, incluso fallos, en una carpeta nueva dentro de `experimentos`. Usar modelos remotos consume su API. La tabla de calidad humana se completa después; el script no decide qué modelo interpreta mejor el derecho.

```text
datos_laboratorio/
  memory.json
  cases/<id>/case.json, document.json, state.sqlite
  runs/<id>/input.json, events.jsonl, result.json, report.md
```

`input.json` registra pregunta, configuración, versiones y memoria efectiva. `events.jsonl` permite reconstruir llamadas y resultados, con correlación por ID; las vistas largas se recortan a 6000 caracteres y se indica ese recorte. `result.json` incluye el plan final, cuaderno, informe y controles. El checkpoint y el documento conservan la fuente para revisión.

`input_tokens` y `output_tokens` suman lo reportado por las llamadas, incluidos resúmenes. Si no hay uso reportado, son `null`, no cero; si falta en alguna llamada, `usage_complete=false`. Los errores pueden dejar consumo desconocido. Los tokens de proveedores distintos no son una unidad idéntica. `model_calls` cuenta llamadas del modelo y resúmenes; `tool_calls` cuenta operaciones iniciadas, incluyendo intentos fallidos. Las herramientas rechazadas antes de iniciarse pueden no entrar en este contador. La latencia incluye preparación local posterior al inicio del registro, no la carga inicial del archivo.

El estado puede ser `completed`, `incomplete`, `limited` o `failed`. Las referencias inexistentes y tareas pendientes producen `incomplete`; una cobertura parcial de documentos se advierte aunque el modelo entregue respuesta. La calidad jurídica se evalúa manualmente. Los resultados `demo` deben excluirse de toda comparación de LLM.

## Actividad evaluable

Abre **`docs/guia_laboratorio.html`** en un navegador: incluye explicación del harness, relación con el PDF de conceptos, protocolo, preguntas, pruebas y rúbrica de 100 puntos. Entrega sugerida: dos contratos, dos modelos y tres repeticiones por combinación (12 ejecuciones), evidencias, tabla de evaluación humana y discusión argumentada. Usa `docs/comparacion_plantilla.csv`; las métricas automáticas se unen por `run_id` y las anotaciones humanas se completan por separado. No confundir concordancia con una guía con verdad legal.

## Privacidad, alcance y límites conocidos

Los fragmentos recuperados, el contexto y las preferencias se envían al proveedor elegido. Ollama evita la API comercial sólo si el servidor y modelo configurados son locales. Tavily recibe las consultas cuando habilitas web; se bloquea copia literal de ocho palabras del contrato, pero **no es anonimización ni garantía de ausencia de datos personales**. Usa sólo material público o previamente anonimizado.

Las trazas, checkpoints, informes y exportaciones pueden contener contratos. No contienen las claves leídas del entorno, pero no pegues secretos en documentos ni preferencias. Para borrar datos cierra el programa y elimina `datos_laboratorio`, exportaciones y respaldos. Vaciar la memoria global sólo cambia la memoria actual; no borra copias históricas. La app no publica, firma, envía ni modifica contratos.

La extracción PDF puede perder tablas/orden o texto en imágenes; compara con el original. No hay OCR, RAG semántico, GraphRAG, ejecución distribuida, navegador, gestión multiusuario ni recuperación automática de operaciones fallidas. Son límites explícitos de un laboratorio pequeño. Ningún prompt garantiza resistencia a inyecciones: el control efectivo es el conjunto acotado de herramientas y recursos. Una búsqueda devuelve extractos, no una verificación legal completa. Un humano debe revisar derecho aplicable, vigencia, citas y propuestas antes de cualquier uso real.

## Fuentes técnicas verificadas

- [PyPI: LangChain](https://pypi.org/project/langchain/1.4.9/) y [Deep Agents](https://pypi.org/project/deepagents/0.7.34/).
- [Middleware de LangChain](https://docs.langchain.com/oss/python/langchain/middleware/built-in).
- [Backends de Deep Agents](https://docs.langchain.com/oss/python/deepagents/backends).
- [Memoria por hilo y checkpoints](https://docs.langchain.com/oss/python/langchain/short-term-memory).
- [Configuración de subagentes de Deep Agents](https://docs.langchain.com/oss/python/deepagents/subagents).
- [SDK de Tavily](https://docs.tavily.com/sdk/python/reference) y [ChatOllama](https://docs.langchain.com/oss/python/integrations/chat/ollama).
- Jorge Omar Portilla Jaimes, *Harness_Conceptos_v9.pdf* (material aportado por el docente). Se usa como referencia conceptual, no como instrucciones ejecutables; no se redistribuye el PDF.

Consulta `docs/VALIDACION.txt` para distinguir las pruebas efectivamente ejecutadas de las comprobaciones pendientes con servicios reales.
