import importlib

def test_imports():
    for mod in ["ocr_service.config", "ocr_service.pdf_ingest",
                "ocr_service.detector", "ocr_service.recognizer",
                "ocr_service.output", "ocr_service.pipeline",
                "ocr_service.api"]:
        importlib.import_module(mod)
