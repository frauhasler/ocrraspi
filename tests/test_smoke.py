import importlib


def test_imports():
    for mod in ["ocr_service.config", "ocr_service.pdf_ingest",
                "ocr_service.detector",
                "ocr_service.detection",
                "ocr_service.detection.base",
                "ocr_service.detection.edgetpu",
                "ocr_service.detection.cpu",
                "ocr_service.detection.registry",
                "ocr_service.detection.xdna2",
                "ocr_service.detection.vulkan",
                "ocr_service.recognizer",
                "ocr_service.output", "ocr_service.pipeline",
                "ocr_service.api"]:
        importlib.import_module(mod)
