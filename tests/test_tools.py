"""Pruebas sin proveedor LLM ni red: evidencia, límites y aislamiento de herramientas."""
from io import BytesIO
from types import SimpleNamespace
import sys

import pytest
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

from laboratorio_contratos.documents import Document, load_document
from laboratorio_contratos.tools import build_tools


def test_text_is_preserved_and_serializable():
    text = "Pago y responsabilidad.\n" * 200
    doc = load_document("../contrato.txt", text.encode())
    assert doc.name == "contrato.txt"
    assert "".join(c["text"] for c in doc.chunks) == text
    assert all(len(c["text"]) <= 1500 for c in doc.chunks)
    assert len(doc.sha256) == 64
    assert Document.from_dict(doc.as_dict()) == doc
    assert "chunks" not in doc.manifest() and "text" not in doc.manifest()


@pytest.mark.parametrize("name,data", [
    ("x.exe", b"hola"), ("x.txt", b""), ("x.txt", b"\xff"),
    ("x.pdf", b"invalid"), ("x.txt", b" " * 20),
    ("x.txt", b"a" * 160_001), ("x.txt", b"a" * (5 * 1024**2 + 1)),
])
def test_invalid_document_is_rejected(name, data):
    with pytest.raises(ValueError):
        load_document(name, data)


def test_image_only_pdf_is_rejected():
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    data = BytesIO()
    writer.write(data)
    with pytest.raises(ValueError, match="OCR"):
        load_document("scan.pdf", data.getvalue())


def test_pdf_page_citations_and_empty_page_warning():
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"):
        DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 260 Td (Payment within thirty days.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.add_blank_page(width=300, height=300)
    data = BytesIO()
    writer.write(data)
    doc = load_document("sample.pdf", data.getvalue())
    assert "Payment within thirty days." in doc.chunks[0]["text"]
    assert doc.chunks[0]["page"] == 1
    assert any("Página 2" in warning for warning in doc.warnings)


def test_pdf_page_limit():
    writer = PdfWriter()
    for _ in range(81):
        writer.add_blank_page(width=100, height=100)
    data = BytesIO()
    writer.write(data)
    with pytest.raises(ValueError, match="80"):
        load_document("long.pdf", data.getvalue())


def test_tools_return_original_evidence_and_no_filesystem_access():
    doc = load_document("c.txt", "El pago vence en treinta días. Responsabilidad ilimitada.".encode())
    tools = {t.name: t for t in build_tools(doc)}
    assert set(tools) == {"listar_fragmentos", "leer_contrato_completo", "leer_fragmento", "buscar_clausulas"}
    assert tools["leer_fragmento"].invoke({"id": "D001"})["text"] == doc.chunks[0]["text"]
    assert "error" in tools["leer_fragmento"].invoke({"id": "../../.env"})
    assert tools["buscar_clausulas"].invoke({"query": "DIAS"})["resultados"][0]["id"] == "D001"
    assert not tools["buscar_clausulas"].invoke({"query": "inexistente"})["resultados"]
    assert "error" in tools["listar_fragmentos"].invoke({"cantidad": 21})


def test_web_requires_explicit_enable_and_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    doc = load_document("c.txt", b"hola")
    assert len(build_tools(doc)) == 4
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        build_tools(doc, web_enabled=True)


def test_web_filters_domains_and_marks_truncation(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-only")
    captured = {}

    def search(**kwargs):
        captured.update(kwargs)
        return {"results": [
            {"url": "https://normas.example.gov/a", "content": "x" * 1900},
            {"url": "https://example.gov.attacker.invalid/a", "content": "no"},
        ]}

    monkeypatch.setitem(sys.modules, "tavily", SimpleNamespace(
        TavilyClient=lambda **kwargs: SimpleNamespace(search=search)))
    doc = load_document("c.txt", b"hola")
    tool = build_tools(doc, True, ["example.gov"])[-1]
    output = tool.invoke({"query": "normas generales contrato"})
    assert len(output["resultados"]) == 1
    assert output["resultados"][0]["extracto_recortado"]
    assert captured["timeout"] == 20
    assert captured["include_answer"] is False


def test_web_copy_barrier_does_not_send_clause(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-only")
    clause = "el cliente podrá terminar este contrato sin previo aviso escrito"
    tool = build_tools(load_document("c.txt", clause.encode()), True)[-1]
    assert "error" in tool.invoke({"query": clause})


def test_full_contract_reader_is_paginated_and_citable():
    doc = load_document("largo.txt", ("Pago mensual. " * 400).encode())
    tools = {t.name: t for t in build_tools(doc)}
    reader = tools["leer_contrato_completo"]
    first = reader.invoke({"inicio": 0, "cantidad": 2})
    assert first["total"] == len(doc.chunks)
    assert first["fragmentos"][0]["id"] == "D001"
    assert first["fragmentos"][0]["text"] == doc.chunks[0]["text"]
    assert first["siguiente"] == 2
    assert "error" in reader.invoke({"cantidad": 9})
