import importlib.util
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).parents[1] / "ai_scientist" / "manuscript_figures.py"
SPEC = importlib.util.spec_from_file_location("manuscript_figures", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
if SPEC.loader is None:
    raise RuntimeError("Could not load manuscript_figures test module")
SPEC.loader.exec_module(MODULE)


def test_existing_valid_reference_is_preserved():
    latex = r"\begin{document}\includegraphics{observed.png}\end{document}"
    result = MODULE.ensure_figure_references(latex, ["observed.png", "other.png"])
    assert result == latex


def test_missing_reference_requires_manuscript_revision():
    latex = r"\begin{document}\includegraphics{model_typo.png}\end{document}"
    with pytest.raises(MODULE.FigureReferenceError) as exc_info:
        MODULE.ensure_figure_references(latex, ["observed.png"])
    assert exc_info.value.audit["invalid"] == ["model_typo.png"]
    assert exc_info.value.audit["available"] == ["observed.png"]
    assert latex == r"\begin{document}\includegraphics{model_typo.png}\end{document}"


def test_omitted_figures_require_manuscript_revision_without_mutating_latex():
    latex = r"\begin{document}Results\end{document}"
    with pytest.raises(MODULE.FigureReferenceError) as exc_info:
        MODULE.ensure_figure_references(latex, ["summary.png"])
    assert exc_info.value.audit["valid"] == []
    assert latex == r"\begin{document}Results\end{document}"


def test_no_available_figures_does_not_force_a_synthetic_reference():
    latex = r"\begin{document}Results\end{document}"
    assert MODULE.ensure_figure_references(latex, []) == latex
