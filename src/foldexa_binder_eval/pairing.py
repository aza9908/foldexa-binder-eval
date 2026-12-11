"""Pair a predicted model with its confidence files and its refold.

Pairing is on an exact ``(job, sample_index)`` key, never on substrings:
``design_1`` is a substring of ``design_10``, and a substring test silently
scored model 1 with model 10's PAE, pLDDT, ipTM or refold.

Several confidence files may belong to one model (Boltz writes
``pae_x_model_0.npz`` beside ``confidence_x_model_0.json``; AlphaFold3 writes
``full_data`` beside ``summary_confidences``). They are returned together in
sorted order. Two files that play the *same* role for one model, or two
refolds for one model, are ambiguous and raise :class:`AmbiguousMatchError`
rather than letting directory order decide.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

__all__ = [
    "AmbiguousMatchError",
    "CONFIDENCE_SUFFIXES",
    "STRUCTURE_SUFFIXES",
    "job_key",
    "match_confidence",
    "match_refold",
]

CONFIDENCE_SUFFIXES = (".json", ".npz")
STRUCTURE_SUFFIXES = (".pdb", ".cif", ".mmcif", ".bcif", ".ent")

# Affixes the predictors bolt onto a shared job name. Stripping them yields a
# key that is identical for a model and its confidence files.
#
#   AlphaFold3  fold_x_model_0.cif   fold_x_full_data_0.json
#                                    fold_x_summary_confidences_0.json
#   Boltz       x_model_0.cif        pae_x_model_0.npz
#                                    confidence_x_model_0.json
#   ColabFold   x_unrelaxed_rank_001_..._model_1.pdb
#                                    x_scores_rank_001_..._model_1.json
_STRIP_PATTERNS = (
    r"^(pae|plddt|confidence|scores|summary_confidences|full_data)_",
    r"_(full_data|summary_confidences|confidences|confidence|scores|model|sample|pae|plddt)",
    r"_(unrelaxed|relaxed)",
)

# The sample index: AlphaFold3 and Boltz put it last, and it is the only
# thing distinguishing sibling models of one job.
_SAMPLE_INDEX = re.compile(r"(\d+)$")

# Words that mark a file as a refold rather than a design.
_REFOLD_TOKEN = re.compile(r"(^|[_\-])refold(ed)?(?=[_\-]|$)")


class AmbiguousMatchError(ValueError):
    """More than one file could belong to the same model."""


def job_key(name: str) -> tuple[str, str]:
    """Split a file stem into ``(job, sample_index)``.

    The job part is shared by a model and its confidence files; the sample
    index distinguishes sibling models within that job. Both must agree
    before two files are paired, because ``fold_x_model_0.cif`` and
    ``fold_x_model_1.cif`` reduce to the same job and would otherwise both
    match ``fold_x_full_data_0.json``.
    """
    key = name.lower()
    for pattern in _STRIP_PATTERNS:
        key = re.sub(pattern, "_", key)
    key = re.sub(r"[_\-]+", "_", key).strip("_")

    match = _SAMPLE_INDEX.search(key)
    if match:
        sample = match.group(1)
        key = key[: match.start()].strip("_")
    else:
        sample = ""
    return key, sample


def _role(path: Path) -> tuple[str, tuple[str, ...]]:
    """What a confidence file is for: its suffix plus the affixes it carries.

    ``pae_x_model_0.npz`` and ``confidence_x_model_0.json`` have different
    roles and are merged. ``x_scores_0.json`` and ``scores_x_0.json`` have the
    same role for the same model, so picking one would be a guess.
    """
    name = path.stem.lower()
    affixes: list[str] = []
    for pattern in _STRIP_PATTERNS:
        affixes.extend(re.findall(pattern, name))
    return path.suffix.lower(), tuple(sorted(affixes))


def _refold_key(name: str) -> tuple[str, str]:
    return job_key(_REFOLD_TOKEN.sub("_", name.lower()))


def _format(paths: Iterable[Path]) -> str:
    return ", ".join(p.name for p in paths)


def match_confidence(structure: Path, candidates: Iterable[Path]) -> list[Path]:
    """Confidence files among ``candidates`` that belong to ``structure``.

    Returns them sorted by path. Raises :class:`AmbiguousMatchError` when two
    files of the same role match the same model.
    """
    job, sample = job_key(structure.stem)
    if not job:
        return []

    found = sorted(
        p
        for p in candidates
        if p.suffix.lower() in CONFIDENCE_SUFFIXES and job_key(p.stem) == (job, sample)
    )

    by_role: dict[tuple[str, tuple[str, ...]], list[Path]] = {}
    for path in found:
        by_role.setdefault(_role(path), []).append(path)
    clashes = [paths for paths in by_role.values() if len(paths) > 1]
    if clashes:
        detail = "; ".join(_format(paths) for paths in clashes)
        raise AmbiguousMatchError(
            f"{structure.name}: more than one confidence file of the same kind "
            f"matches this model ({detail}). Remove the extra file or pass "
            "--confidence explicitly."
        )
    return found


def match_refold(structure: Path, candidates: Iterable[Path]) -> Path | None:
    """The one refold among ``candidates`` named after ``structure``.

    A refold matches when its stem, with ``refold``/``refolded`` removed,
    reduces to the same ``(job, sample_index)`` key as the design. Returns
    ``None`` when nothing matches and raises :class:`AmbiguousMatchError`
    when more than one file does.
    """
    key = _refold_key(structure.stem)
    if not key[0]:
        return None
    own = structure.resolve()
    found = sorted(
        p
        for p in candidates
        if p.suffix.lower() in STRUCTURE_SUFFIXES
        and _refold_key(p.stem) == key
        and p.resolve() != own
    )
    if len(found) > 1:
        raise AmbiguousMatchError(
            f"{structure.name}: more than one refold matches this model "
            f"({_format(found)}). Keep one, or score it with `score --refold`."
        )
    return found[0] if found else None
