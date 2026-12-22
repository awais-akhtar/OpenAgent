"""Explicit later-phase offline Qwen4 media comparison command."""


def main(argv=None):
    from .k3_media_cli import run_media_cli
    from .qwen4_media import run_media_configuration

    return run_media_cli(
        argv,
        "Pinned complete Qwen4 processor-media comparison",
        run_media_configuration,
        lambda report: report["passed"],
    )


if __name__ == "__main__":
    raise SystemExit(main())
