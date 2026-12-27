"""Run the same local benchmark as the polyglot-asr CLI."""

import sys

from polyglot_asr.cli import main

if __name__ == "__main__":
    main(["benchmark-edge", *sys.argv[1:]])
