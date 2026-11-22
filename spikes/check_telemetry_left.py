"""Fail if any Relate usage-metrics file is left under ``$HOME/.config/relate``.

CI runs this as the last step of each job that runs Relate. The repository's
launchers pass ``DO_NOT_TRACK=1`` (``preflight/paths.py`` ``CHILD_ENV``,
``scripts/relate``); a Relate launch that bypassed them would spool
``telemetry-*`` files there. This sees only the files still present when it
runs. A missing directory is the only state read as "none": any other error
while looking (no permission on a parent, an unreadable subdirectory) fails.

    python3 -I spikes/check_telemetry_left.py
"""

from __future__ import annotations

import os
import sys


def _raise(err: OSError) -> None:
    raise err


def main() -> int:
    root = os.path.join(os.path.expanduser("~"), ".config", "relate")
    try:
        os.stat(root)
    except FileNotFoundError:
        print(f"no {root}")
        return 0
    left = []
    for parent, _dirs, files in os.walk(root, onerror=_raise):
        left += [os.path.join(parent, f) for f in files if f.startswith("telemetry-")]
    for path in sorted(left):
        print(path)
    print(f"telemetry-* files left under {root}: {len(left)}")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
