import importlib.util
import json
from pathlib import Path
import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location("export_print_pdf", Path(__file__).parents[1] / "scripts/export_print_pdf.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def test_print_pdf(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"count": 1, "errors": []}))
    for side in ("front", "back"):
        Image.new("RGB", (145, 95), "white").save(tmp_path / f"territorio_001_{side}.jpg")
    output = tmp_path / "print.pdf"
    assert module.make_pdf(tmp_path, output) == 2
    assert output.read_bytes().startswith(b"%PDF-1.4")
    assert b"/Count 2" in output.read_bytes()

def test_print_pdf_rejects_errors(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"count": 1, "errors": ["error"]}))
    with pytest.raises(ValueError):
        module.make_pdf(tmp_path, tmp_path / "print.pdf")
