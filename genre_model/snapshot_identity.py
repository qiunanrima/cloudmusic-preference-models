"""Exact basename identities for playlist filename text snapshots."""

from collections.abc import Iterable
from os.path import abspath
from pathlib import Path


def verified_basenames(lines: Iterable[str]) -> set[str]:
    """Return exact basenames after checking for ambiguous path identities.

    Strip whitespace, skip blank lines, and deduplicate repeated paths.
    Normalize paths lexically to absolute native paths without resolving
    symlinks or checking the filesystem. Basenames retain their original case;
    path equality follows the native pathlib.Path rules. On ambiguity, report
    only the number of colliding basenames, never names or paths.
    """
    paths_by_basename: dict[str, set[Path]] = {}
    for line in lines:
        text = line.strip()
        if not text:
            continue
        path = Path(abspath(text))
        paths_by_basename.setdefault(path.name, set()).add(path)

    collision_count = sum(len(paths) > 1 for paths in paths_by_basename.values())
    if collision_count:
        raise ValueError(f"{collision_count} colliding basename(s)")
    return set(paths_by_basename)
