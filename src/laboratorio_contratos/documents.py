"""Extracción local: los contratos son datos, nunca instrucciones del sistema."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

MAX_BYTES, MAX_PAGES, MAX_CHARS, CHUNK_CHARS = 5 * 1024**2, 80, 160_000, 1500


@dataclass
class Document:
    name: str
    sha256: str
    chunks: list[dict]
    warnings: list[str]

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Document":
        return cls(**data)

    def manifest(self) -> dict:
        """Índice pequeño para el prompt; el texto se recupera mediante herramientas."""
        return {"name": self.name, "sha256": self.sha256,
                "fragmentos": len(self.chunks),
                "caracteres": sum(len(c["text"]) for c in self.chunks),
                "localizacion": "página PDF" if self.name.lower().endswith(".pdf") else "bloque de texto",
                "warnings": self.warnings}


def load_document(name: str, data: bytes) -> Document:
    """Acepta PDF con texto o TXT/MD UTF-8; rechaza exceso de tamaño sin recortar."""
    name = Path(name.replace("\\", "/")).name
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise ValueError("Formato admitido: PDF, TXT o MD.")
    if not data or len(data) > MAX_BYTES:
        raise ValueError("El archivo debe contener datos y ocupar como máximo 5 MiB.")
    warnings = []
    if suffix == ".pdf":
        try:
            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted:
                raise ValueError("El PDF está cifrado. Exporta una copia accesible.")
            if len(reader.pages) > MAX_PAGES:
                raise ValueError("Máximo 80 páginas; divide el contrato explícitamente.")
            pages = []
            total = 0
            for number, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ""
                total += len(text)
                if total > MAX_CHARS:
                    raise ValueError("Máximo 160000 caracteres; no se recortó el documento.")
                if not text.strip():
                    warnings.append(f"Página {number} sin texto extraíble: puede requerir OCR.")
                pages.append((number, text))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("No se pudo leer el PDF. Comprueba que sea válido y contenga texto.") from exc
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Guarda el archivo de texto con codificación UTF-8.") from exc
        pages = [(1, text)]
    if sum(len(t) for _, t in pages) > MAX_CHARS:
        raise ValueError("Máximo 160000 caracteres; no se recortó el documento.")
    if not any(t.strip() for _, t in pages):
        raise ValueError("No hay texto extraíble. Los PDF escaneados requieren OCR externo.")
    chunks = []
    for page, text in pages:
        for offset in range(0, len(text), CHUNK_CHARS):
            number = len(chunks) + 1
            chunks.append({"id": f"D{number:03}", "page": page if suffix == ".pdf" else number,
                           "text": text[offset:offset + CHUNK_CHARS]})
    return Document(name, sha256(data).hexdigest(), chunks, warnings)
