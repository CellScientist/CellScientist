"""Contracts for the modular real-data experiment pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentModuleSpec:
    number: int
    name: str
    responsibility: str
    required_outputs: tuple[str, ...]
    forbidden_work: tuple[str, ...]


REAL_DATA_MODULES = {
    1: ExperimentModuleSpec(
        number=1,
        name="core_analysis",
        responsibility=(
            "Construct the contract-defined cohort and analysis-unit table, derive "
            "the primary exposure/features, fit only the primary estimand, and run "
            "the minimum diagnostic needed to know whether that fit is interpretable."
        ),
        required_outputs=(
            "primary_result.json",
            "analysis_units.csv",
            "cohort_attrition.csv",
            "experiment_data.npz",
        ),
        forbidden_work=(
            "bootstrap, permutation, or other repeated resampling",
            "falsification or negative-control analyses",
            "sensitivity, ablation, or independent-validation analyses",
            "plot or figure generation",
        ),
    ),
    2: ExperimentModuleSpec(
        number=2,
        name="resampling_validation",
        responsibility=(
            "Read the frozen Stage 1 analysis-unit artifact and execute only the "
            "prespecified patient-level resampling or stability validation."
        ),
        required_outputs=(
            "validation_result.json",
            "resampling_records.csv",
            "resampling_assignments.csv",
            "experiment_data.npz",
            "invariant_checks.json",
        ),
        forbidden_work=(
            "rebuilding the cohort from raw or canonical source tables",
            "changing the primary estimand, endpoint, threshold, or feature definition",
            "falsification, sensitivity, ablation, or independent validation",
            "plot or figure generation",
        ),
    ),
    3: ExperimentModuleSpec(
        number=3,
        name="falsification_controls",
        responsibility=(
            "Read frozen upstream artifacts and run only the Research Contract's "
            "required falsification tests and negative controls."
        ),
        required_outputs=(
            "falsification_results.json",
            "falsification_records.csv",
            "experiment_data.npz",
            "invariant_checks.json",
        ),
        forbidden_work=(
            "rebuilding or retuning the primary analysis",
            "repeating the Stage 2 bootstrap or stability analysis",
            "sensitivity, ablation, or independent validation",
            "plot or figure generation",
        ),
    ),
    4: ExperimentModuleSpec(
        number=4,
        name="sensitivity_validation",
        responsibility=(
            "Read frozen upstream artifacts and run only prespecified sensitivity, "
            "ablation, and independent-validation analyses without changing the "
            "primary claim."
        ),
        required_outputs=(
            "sensitivity_results.json",
            "sensitivity_records.csv",
            "experiment_data.npz",
            "invariant_checks.json",
        ),
        forbidden_work=(
            "rebuilding or optimizing the primary analysis against its observed result",
            "repeating the Stage 2 resampling module",
            "repeating the Stage 3 falsification module",
            "plot or figure generation inside the analysis module",
        ),
    ),
}


def stage_number(stage_name: str | None) -> int | None:
    if not stage_name:
        return None
    prefix = stage_name.split("_", 1)[0]
    return int(prefix) if prefix.isdigit() else None


def get_module_spec(stage_name: str | None) -> ExperimentModuleSpec | None:
    number = stage_number(stage_name)
    return REAL_DATA_MODULES.get(number) if number is not None else None


def module_prompt_lines(stage_name: str | None) -> list[str]:
    spec = get_module_spec(stage_name)
    if spec is None:
        return []
    return [
        f"CURRENT MODULE: Stage {spec.number} / {spec.name}",
        f"ONLY RESPONSIBILITY: {spec.responsibility}",
        "REQUIRED OUTPUTS: " + ", ".join(spec.required_outputs),
        "OUT OF SCOPE FOR THIS MODULE:",
        *[f"  - {item}" for item in spec.forbidden_work],
    ]
