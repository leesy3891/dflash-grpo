"""Trace collection entry point: ``python -m train.collect {sets,capture} ...`` from the repository root."""
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("capture", "sets"):
        print("usage: python -m train.collect {sets,capture} ...", file=sys.stderr)
        return 2
    if argv[0] == "capture":
        from .capture import main as run
    else:
        from .sets import main as run
    return run(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
