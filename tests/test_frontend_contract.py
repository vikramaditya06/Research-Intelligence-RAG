"""Exercise the Streamlit page against lightweight UI/API doubles."""
from __future__ import annotations

import runpy
import sys
from types import ModuleType, SimpleNamespace

import requests


def test_frontend_uses_document_ids_as_multiselect_values(monkeypatch):
    calls = {}

    class FakeColumn:
        def caption(self, *_args, **_kwargs):
            return None

        def button(self, *_args, **_kwargs):
            return False

        def number_input(self, _label, **kwargs):
            return kwargs.get("value")

    class FakeStreamlit:
        def __init__(self):
            self.sidebar = self

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def set_page_config(self, **_kwargs):
            pass

        def text_input(self, _label, value="", **_kwargs):
            return value

        def header(self, *_args, **_kwargs):
            pass

        def file_uploader(self, *_args, **_kwargs):
            return None

        def button(self, *_args, **_kwargs):
            return False

        def title(self, *_args, **_kwargs):
            pass

        def caption(self, *_args, **_kwargs):
            pass

        def subheader(self, *_args, **_kwargs):
            pass

        def warning(self, *_args, **_kwargs):
            pass

        def error(self, *_args, **_kwargs):
            pass

        def multiselect(self, _label, options, format_func=None, **_kwargs):
            calls["options"] = list(options)
            calls["labels"] = [format_func(value) for value in options]
            return []

        def selectbox(self, _label, options, format_func=None, **_kwargs):
            options = list(options)
            return options[0] if options else None

        def columns(self, _spec, **_kwargs):
            return [FakeColumn(), FakeColumn()]

        def text_area(self, *_args, **_kwargs):
            return ""

        def checkbox(self, *_args, **kwargs):
            return kwargs.get("value", False)

        def stop(self):
            raise RuntimeError("st.stop called")

    fake_st = FakeStreamlit()
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    monkeypatch.setattr(
        requests,
        "get",
        lambda *_args, **_kwargs: SimpleNamespace(
            ok=True,
            json=lambda: [{"id": "doc-id", "filename": "paper.pdf", "year": 2024}],
        ),
    )

    runpy.run_path("frontend/streamlit_app.py", run_name="frontend_smoke")

    assert calls["options"] == ["doc-id"]
    assert calls["labels"] == ["paper.pdf (2024)"]
    assert all(isinstance(option, str) for option in calls["options"])


def test_frontend_exposes_retrieval_only_and_bounded_query_timeout():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "frontend/streamlit_app.py").read_text(encoding="utf-8")
    assert "retrieval_only = st.checkbox" in source
    assert '\"retrieval_only\": retrieval_only' in source
    assert 'timeout=(5, 120)' in source
    assert "Gemini API quota is exhausted for this request" in source
    assert "/quality" in source
    assert "dense_rank" in source
    assert "bm25_rank" in source
    assert "Force OCR for this PDF" in source
    assert "Compare embedded PDF text against OCR" in source
    assert "Re-index selected document" in source
    assert "consumes embedding quota" in source
