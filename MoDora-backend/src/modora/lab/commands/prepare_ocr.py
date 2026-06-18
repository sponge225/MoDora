from __future__ import annotations

import argparse
import logging
import os
from dataclasses import replace

from modora.core.infra.logging.setup import configure_logging
from modora.core.infra.ocr.manager import ensure_ocr_model_loaded, get_ocr_model
from modora.core.settings import Settings


def register(sub: argparse._SubParsersAction) -> None:
    """Register the OCR preparation subcommand."""
    p = sub.add_parser("prepare-ocr", help="Download/warm up Paddle OCR models")
    p.add_argument(
        "--device",
        default=None,
        help="OCR device override, e.g. cpu. Defaults to the loaded config value.",
    )
    p.add_argument(
        "--lang",
        default=None,
        help="OCR language override. Defaults to the loaded config value.",
    )
    p.set_defaults(_handler=_handle_prepare_ocr)


def prepare_ocr(config_path: str | None, device: str | None, lang: str | None) -> None:
    """Load and warm up the configured OCR model.

    PaddleOCR/PaddleX download PP-StructureV3 model artifacts lazily when the
    model is created. This command makes that step explicit before ingestion.
    """
    if config_path:
        os.environ["MODORA_CONFIG"] = config_path

    settings = Settings.load(config_path)
    overrides = {}
    if device:
        overrides["ocr_device"] = device
    if lang:
        overrides["ocr_lang"] = lang
    if overrides:
        settings = replace(settings, **overrides)

    logger = logging.getLogger("modora.prepare_ocr")
    configure_logging(settings)
    logger.info(
        "preparing OCR model",
        extra={
            "ocr_model": settings.ocr_model,
            "ocr_device": settings.ocr_device,
            "ocr_lang": settings.ocr_lang,
            "ocr_text_recognition_batch_size": settings.ocr_text_recognition_batch_size,
        },
    )

    ensure_ocr_model_loaded(settings, logger)
    model = get_ocr_model(settings=settings)
    if model is None:
        raise RuntimeError("OCR model did not initialize")

    logger.info(
        "OCR model warmup finished",
        extra={
            "ocr_model": settings.ocr_model,
            "ocr_device": getattr(model, "device", settings.ocr_device),
            "ocr_lang": getattr(model, "lang", settings.ocr_lang),
        },
    )


def _handle_prepare_ocr(args: argparse.Namespace, logger: logging.Logger) -> int:
    try:
        prepare_ocr(
            config_path=(getattr(args, "config", None) or "").strip() or None,
            device=(getattr(args, "device", None) or "").strip() or None,
            lang=(getattr(args, "lang", None) or "").strip() or None,
        )
    except Exception as e:
        logger.exception("OCR preparation failed", extra={"error": str(e)})
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="modora-prepare-ocr")
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--lang", default=None)
    args = parser.parse_args(argv)

    settings = Settings.load(args.config)
    configure_logging(settings)
    logger = logging.getLogger("modora.prepare_ocr")
    return _handle_prepare_ocr(args, logger)


if __name__ == "__main__":
    raise SystemExit(main())
