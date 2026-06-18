from __future__ import annotations

import argparse
import logging

from modora.core.infra.logging.context import new_id, run_scope
from modora.core.infra.logging.setup import configure_logging
from modora.core.settings import Settings
from modora.lab.commands import (
    register_build_tree,
    register_batch_qa,
    register_config,
    register_evaluate,
    register_financebench,
    register_health,
    register_prepare_ocr,
    register_preprocess,
    register_qa,
    register_cache_images,
)


_COMMAND_REGISTERS = {
    "build-tree": register_build_tree,
    "health": register_health,
    "config-show": register_config,
    "qa": register_qa,
    "batch-qa": register_batch_qa,
    "evaluate": register_evaluate,
    "financebench-prepare": register_financebench,
    "financebench-qa": register_financebench,
    "financebench-qa-multidoc": register_financebench,
    "financebench-evaluate": register_financebench,
    "prepare-ocr": register_prepare_ocr,
    "ocr": register_preprocess,
    "cache-images": register_cache_images,
}


def main(argv: list[str] | None = None) -> int:
    argv_list = list(argv) if argv is not None else None
    if argv_list is None:
        import sys

        argv_list = sys.argv[1:]

    if "-h" in argv_list or "--help" in argv_list:
        help_index = min(
            [i for i, value in enumerate(argv_list) if value in {"-h", "--help"}]
        )
        non_option_args = [value for value in argv_list[:help_index] if not value.startswith("-")]
        if not non_option_args:
            commands = ", ".join(_COMMAND_REGISTERS)
            print("usage: modora [-h] [--config CONFIG] [--run-id RUN_ID] <command> ...")
            print()
            print("commands:")
            print(f"  {commands}")
            return 0

    bootstrap = argparse.ArgumentParser(prog="modora", add_help=False)
    bootstrap.add_argument("--config", default=None)
    bootstrap.add_argument("--run-id", default=None)
    bootstrap.add_argument("cmd", nargs="?")
    known, _ = bootstrap.parse_known_args(argv_list)

    parser = argparse.ArgumentParser(prog="modora")
    parser.add_argument("--config", default=None)
    parser.add_argument("--run-id", default=None)

    sub = parser.add_subparsers(dest="cmd", required=True)

    if known.cmd in _COMMAND_REGISTERS:
        _COMMAND_REGISTERS[known.cmd](sub)
    else:
        for register in dict.fromkeys(_COMMAND_REGISTERS.values()):
            register(sub)

    args = parser.parse_args(argv_list)

    settings = Settings.load(args.config)
    configure_logging(settings)
    logger = logging.getLogger("modora.lab")

    run_id = args.run_id or new_id("run_", 8)
    with run_scope(run_id):
        handler = getattr(args, "_handler", None)
        if handler is None:
            logger.error("no handler for command", extra={"cmd": args.cmd})
            return 2
        return int(handler(args, logger))


if __name__ == "__main__":
    raise SystemExit(main())
