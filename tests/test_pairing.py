"""Pairing a model with its confidence files and its refold.

Every case here used to pass a substring test: ``design_1`` is a substring of
``design_10``, so model 1 could be scored with model 10's PAE, pLDDT and
ipTM, or with model 10's refold. The report looked plausible either way.
"""

from __future__ import annotations

import json
import shutil

import pytest
from click.testing import CliRunner

from foldexa_binder_eval.adapters.boltzgen import discover_boltzgen_run
from foldexa_binder_eval.cli import _auto_confidence, main
from foldexa_binder_eval.pairing import AmbiguousMatchError, match_refold


# ----------------------------------------------------------------------
# confidence files beside a structure
# ----------------------------------------------------------------------
def test_model_1_does_not_take_model_10_scores(tmp_path, two_chain_pdb):
    for i in (1, 10):
        shutil.copy(two_chain_pdb, tmp_path / f"design_{i}.pdb")
        (tmp_path / f"design_{i}_scores.json").write_text("{}")

    assert _auto_confidence(tmp_path / "design_1.pdb", ()) == [
        tmp_path / "design_1_scores.json"
    ]
    assert _auto_confidence(tmp_path / "design_10.pdb", ()) == [
        tmp_path / "design_10_scores.json"
    ]


def test_model_2_does_not_take_model_20_scores(tmp_path, two_chain_pdb):
    for i in (2, 20):
        shutil.copy(two_chain_pdb, tmp_path / f"design_{i}.pdb")
        (tmp_path / f"design_{i}_scores.json").write_text("{}")

    assert _auto_confidence(tmp_path / "design_2.pdb", ()) == [
        tmp_path / "design_2_scores.json"
    ]


def test_model_1_with_only_model_10_scores_finds_nothing(tmp_path, two_chain_pdb):
    shutil.copy(two_chain_pdb, tmp_path / "design_1.pdb")
    (tmp_path / "design_10_scores.json").write_text("{}")

    assert _auto_confidence(tmp_path / "design_1.pdb", ()) == []


def test_boltz_sibling_files_are_merged_in_sorted_order(tmp_path, two_chain_pdb):
    shutil.copy(two_chain_pdb, tmp_path / "x_model_0.cif")
    for name in ("pae_x_model_0.npz", "confidence_x_model_0.json", "pae_x_model_10.npz"):
        (tmp_path / name).write_text("")

    assert _auto_confidence(tmp_path / "x_model_0.cif", ()) == [
        tmp_path / "confidence_x_model_0.json",
        tmp_path / "pae_x_model_0.npz",
    ]


# ----------------------------------------------------------------------
# refolds in batch --refold-dir
# ----------------------------------------------------------------------
def test_batch_does_not_use_model_10_refold_for_model_1(tmp_path, two_chain_pdb):
    designs = tmp_path / "designs"
    refolds = tmp_path / "refolds"
    designs.mkdir()
    refolds.mkdir()
    shutil.copy(two_chain_pdb, designs / "design_1.pdb")
    # Only design_10 has a refold. design_1 must report the metric as missing,
    # not borrow design_10's.
    shutil.copy(two_chain_pdb, refolds / "design_10.pdb")

    out = tmp_path / "campaign"
    result = CliRunner().invoke(
        main,
        [
            "batch", str(designs), "--pattern", "*.pdb",
            "-b", "B", "-t", "A", "--profile", "screen",
            "--no-sc", "--refold-dir", str(refolds), "--out", str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(out.with_suffix(".json").read_text())
    (design,) = payload["designs"]
    assert design["design_id"] == "design_1"
    assert design["metrics"]["binder_rmsd"]["value"] is None


def test_batch_pairs_each_model_with_its_own_refold(tmp_path, two_chain_pdb):
    designs = tmp_path / "designs"
    refolds = tmp_path / "refolds"
    designs.mkdir()
    refolds.mkdir()
    for i in (1, 10):
        shutil.copy(two_chain_pdb, designs / f"design_{i}.pdb")
        shutil.copy(two_chain_pdb, refolds / f"design_{i}_refold.pdb")

    out = tmp_path / "campaign"
    result = CliRunner().invoke(
        main,
        [
            "batch", str(designs), "--pattern", "*.pdb",
            "-b", "B", "-t", "A", "--profile", "screen",
            "--no-sc", "--refold-dir", str(refolds), "--out", str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(out.with_suffix(".json").read_text())
    for design in payload["designs"]:
        assert design["metrics"]["binder_rmsd"]["value"] is not None, design["design_id"]


# ----------------------------------------------------------------------
# BoltzGen adapter
# ----------------------------------------------------------------------
def test_boltzgen_confidences_do_not_cross_models(tmp_path, two_chain_pdb):
    for i in (1, 10):
        shutil.copy(two_chain_pdb, tmp_path / f"design_{i}.cif")
        (tmp_path / f"design_{i}_confidence.json").write_text("{}")

    run = discover_boltzgen_run(tmp_path)
    assert run.confidences["design_1"] == [tmp_path / "design_1_confidence.json"]
    assert run.confidences["design_10"] == [tmp_path / "design_10_confidence.json"]


def test_boltzgen_refolds_pair_by_exact_key(tmp_path, two_chain_pdb):
    for i in (1, 10):
        shutil.copy(two_chain_pdb, tmp_path / f"design_{i}.cif")
    shutil.copy(two_chain_pdb, tmp_path / "design_10_refold.cif")

    run = discover_boltzgen_run(tmp_path)
    pairs = {design.stem: refold for design, refold, _ in run.pairs()}
    assert pairs["design_1"] is None
    assert pairs["design_10"] == tmp_path / "design_10_refold.cif"


# ----------------------------------------------------------------------
# ambiguity is an error, not a coin toss
# ----------------------------------------------------------------------
def test_two_confidence_files_of_one_kind_raise(tmp_path, two_chain_pdb):
    structure = tmp_path / "design_1.pdb"
    shutil.copy(two_chain_pdb, structure)
    (tmp_path / "design_1_scores.json").write_text("{}")
    (tmp_path / "scores_design_1.json").write_text("{}")

    with pytest.raises(AmbiguousMatchError, match="design_1_scores.json, scores_design_1.json"):
        _auto_confidence(structure, ())


def test_score_reports_ambiguous_confidence_clearly(tmp_path, two_chain_pdb):
    structure = tmp_path / "design_1.pdb"
    shutil.copy(two_chain_pdb, structure)
    (tmp_path / "design_1_scores.json").write_text("{}")
    (tmp_path / "scores_design_1.json").write_text("{}")

    result = CliRunner().invoke(main, ["score", str(structure), "-b", "B", "-t", "A"])
    assert result.exit_code != 0
    assert "more than one confidence file" in result.output


def test_explicit_confidence_bypasses_ambiguity(tmp_path, two_chain_pdb):
    structure = tmp_path / "design_1.pdb"
    shutil.copy(two_chain_pdb, structure)
    chosen = tmp_path / "design_1_scores.json"
    chosen.write_text("{}")
    (tmp_path / "scores_design_1.json").write_text("{}")

    assert _auto_confidence(structure, (str(chosen),)) == [chosen]


def test_two_refolds_for_one_model_raise(tmp_path):
    refolds = [tmp_path / "design_1.pdb", tmp_path / "design_1_refold.cif"]
    with pytest.raises(AmbiguousMatchError, match="more than one refold"):
        match_refold(tmp_path / "designs" / "design_1.cif", refolds)


def test_refold_match_ignores_the_design_itself(tmp_path, two_chain_pdb):
    design = tmp_path / "design_1.pdb"
    refold = tmp_path / "design_1_refold.pdb"
    shutil.copy(two_chain_pdb, design)
    shutil.copy(two_chain_pdb, refold)
    assert match_refold(design, sorted(tmp_path.iterdir())) == refold


def test_boltzgen_ambiguous_refold_raises(tmp_path, two_chain_pdb):
    shutil.copy(two_chain_pdb, tmp_path / "design_1.cif")
    shutil.copy(two_chain_pdb, tmp_path / "design_1_refold.cif")
    shutil.copy(two_chain_pdb, tmp_path / "refold_design_1.pdb")

    with pytest.raises(AmbiguousMatchError):
        discover_boltzgen_run(tmp_path)
