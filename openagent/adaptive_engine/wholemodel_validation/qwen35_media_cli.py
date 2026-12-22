"""Explicit offline Qwen3.5 media comparison entry point for a later phase."""


def main(argv=None):
    from .k3_media_cli import run_media_cli
    from .qwen35_media import run_media_configuration

    return run_media_cli(
        argv,
        "Pinned complete Qwen3.5 processor-media comparison",
        run_media_configuration,
        lambda report: report["passed"],
    )


if __name__ == "__main__":
    raise SystemExit(main())
