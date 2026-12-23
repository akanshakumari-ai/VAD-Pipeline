"""Allow running the package as `python -m interview_vad`."""

import sys

from interview_vad.cli import main

if __name__ == "__main__":
    sys.exit(main())

