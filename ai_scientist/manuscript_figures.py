"""Static figure-reference checks shared by the manuscript writers.

The language model chooses which real-data plots to discuss.  This module only
checks that its choices resolve to materialized artifacts; it never substitutes
one scientific figure for another or writes a caption on the model's behalf.
"""

from __future__ import annotations

import re
from pathlib import Path


_GRAPHIC_RE = re.compile(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}")


class FigureReferenceError(ValueError):
    """Raised when manuscript figure references violate the artifact contract."""

    def __init__(self, audit: dict[str, list[str]]):
        self.audit = audit
        reasons = []
        if audit["invalid"]:
            reasons.append("missing files: " + ", ".join(audit["invalid"]))
        if audit["available"] and not audit["valid"]:
            reasons.append("no materialized result figure is referenced")
        super().__init__("; ".join(reasons) or "invalid manuscript figure references")


def audit_figure_references(latex: str, plot_names: list[str]) -> dict[str, list[str]]:
    """Return referenced, valid, and invalid figure filenames."""
    available = {Path(name).name for name in plot_names}
    referenced = [Path(item).name for item in _GRAPHIC_RE.findall(latex)]
    return {
        "referenced": referenced,
        "valid": sorted({item for item in referenced if item in available}),
        "invalid": sorted({item for item in referenced if item not in available}),
        "available": sorted(available),
    }


def ensure_figure_references(
    latex: str,
    plot_names: list[str],
) -> str:
    """Return unchanged LaTeX when all figure references satisfy the contract.

    The caller must send a failed audit back through manuscript revision.  A
    filename-only layer cannot know whether replacing a plot would preserve the
    surrounding caption or scientific claim, so silent repair is forbidden.
    """
    audit = audit_figure_references(latex, plot_names)
    if audit["invalid"] or (audit["available"] and not audit["valid"]):
        raise FigureReferenceError(audit)
    return latex
