"""Repository access shared by the Simulator, Board and Capabilities: the root, run-file headers and the test-tier guard.

A run file's header is its first few kilobytes, where every report and launch record in runs/
writes its launch id, tier and preregistration. Reading only that much answers "which tier,
which preregistration" without loading any value the file holds, which is how the Board shows
that a test-tier report exists without reading it.
"""

import importlib
import os
import re
import sys
import threading
from pathlib import Path

ROOT_ENV = "OCMDP_LAB_ROOT"
HEADER_BYTES = 2048  # every report and launch record names its tier and preregistration within its first few hundred bytes
LEARNED_TIERS = ("dev", "val")  # the only tiers whose reports and checkpoints the app may open

_TIER = re.compile(r'"tier"\s*:\s*"([^"]*)"')
_SLUG = re.compile(r'"prereg_slug"\s*:\s*"([^"]*)"')
_PREREG = re.compile(r'"prereg"\s*:\s*"(?:[^"]*/)?([^"/]+?)\.ya?ml"')
_LAUNCH = re.compile(r'"launch_id"\s*:\s*"([^"]*)"')
_import_lock = threading.Lock()


def default_root() -> Path:
    """The repository root: $OCMDP_LAB_ROOT when set, otherwise the folder that contains app/."""
    configured = os.environ.get(ROOT_ENV)
    return Path(configured).resolve() if configured else Path(__file__).resolve().parents[1]


def read_header(path: Path) -> dict:
    """Tier, preregistration slug and launch id from the first HEADER_BYTES of a JSON run file.

    The slug is the top-level `prereg_slug`, or else the stem of `args.prereg`, which is how
    training and phase reports name their preregistration. A field the header does not carry is None.
    """
    with open(path, "rb") as handle:
        head = handle.read(HEADER_BYTES).decode("utf-8", errors="replace")
    tier, slug, prereg, launch = (pattern.search(head) for pattern in (_TIER, _SLUG, _PREREG, _LAUNCH))
    return {
        "tier": tier.group(1) if tier else None,
        "prereg_slug": (slug.group(1) or None) if slug else (prereg.group(1) if prereg else None),
        "launch_id": launch.group(1) if launch else None,
    }


def declares_test_tier(path: Path) -> bool:
    """True when a JSON file's header names the test tier; such a file is never opened past its header."""
    return path.suffix == ".json" and read_header(path)["tier"] == "test"


def inside(root: Path, path: Path) -> bool:
    """Whether `path` resolves to a location under `root`."""
    return path.resolve().is_relative_to(root.resolve())


def experiment_module(root: Path, name: str):
    """Import experiments/<name>.py the way the test suite does: experiments/ on sys.path only for the import."""
    with _import_lock:
        if name in sys.modules:
            return sys.modules[name]
        folder = str(root / "experiments")
        sys.path.insert(0, folder)
        try:
            return importlib.import_module(name)
        finally:
            sys.path.remove(folder)
