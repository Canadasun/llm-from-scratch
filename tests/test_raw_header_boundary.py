import pytest

from evals import raw_header_boundary as boundary


def test_first_explicit_dedent_preserves_nested_and_multiline_content():
    body = '    if True:\n        return """one\ntwo"""\n    return None\n'
    assert boundary.first_body("def f():\n", body + "def next_function():\n") == body
    assert boundary.first_body("def f():\n", body) is None
    assert boundary.first_body("def f():\n", "    return (\n") is None


def test_functional_mode_fails_closed_without_linux(monkeypatch):
    monkeypatch.setattr(boundary, "validate", lambda *args, **kwargs: None)
    monkeypatch.setattr(boundary, "sandbox_preflight", lambda: {"available": False})
    monkeypatch.setattr(boundary, "score_response", lambda *args: pytest.fail("unexpected execution"))
    with pytest.raises(RuntimeError, match="Linux sandbox unavailable"):
        boundary.measure({"meta": {"wrapper": boundary.RAW_WRAPPER}}, {}, functional=True)
