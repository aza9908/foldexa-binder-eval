"""Command line interface."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import click

from . import __version__
from .metrics import METRICS, TIERS, evaluate_candidate
from .pairing import AmbiguousMatchError, job_key, match_confidence, match_refold
from .report import render_table, write_csv, write_html, write_json
from .thresholds import (
    ProfileShadowWarning,
    ThresholdProfile,
    builtin_profiles,
    load_profile,
    shipped_profile_shadowed_by,
)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="foldexa-binder-eval")
def main() -> None:
    """Score binder candidates against a target on twelve metrics.

    Collects the confidence output of a structure predictor (RoseTTAFold3,
    BoltzGen/Boltz, AlphaFold2/3), the interface-aware PAE scores of ipSAE,
    and structure-derived interface and developability metrics into one
    pass/fail decision.
    """


def _load_profile(spec: str) -> ThresholdProfile:
    """load_profile, with a shadowed shipped profile reported on stderr."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ProfileShadowWarning)
        prof = load_profile(spec)
    for warning in caught:
        if issubclass(warning.category, ProfileShadowWarning):
            click.secho(f"warning: {warning.message}", fg="yellow", err=True)
        else:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )
    return prof


# Exit status of `batch` when at least one candidate could not be scored.
# Distinct from 1 so a wrapper can tell "a design failed the gate" apart from
# "the run is incomplete".
BATCH_ERROR_EXIT = 2


class _BatchError(click.ClickException):
    exit_code = BATCH_ERROR_EXIT


# ----------------------------------------------------------------------
# File pairing lives in pairing.py; these names are kept for callers and tests.
_job_key = job_key


def _auto_confidence(structure: Path, explicit: tuple[str, ...]) -> list[Path]:
    """Find the confidence files that belong to this structure.

    Matching is on the exact job key *and* sample index (see
    :mod:`foldexa_binder_eval.pairing`), so ``design_1`` never picks up
    ``design_10``'s scores. Raises :class:`AmbiguousMatchError` when two
    files of the same kind match one model.
    """
    if explicit:
        return [Path(p) for p in explicit]
    return match_confidence(structure, structure.parent.iterdir())


@main.command()
@click.argument("structure", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--confidence",
    "-c",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Predictor confidence file (.json / .npz). Repeatable. "
    "Auto-detected from the structure's directory when omitted.",
)
@click.option(
    "--refold",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Independent refold of the binder sequence, for the RMSD metric.",
)
@click.option("--binder-chain", "-b", default=None, help="Binder chain id. Default: first chain.")
@click.option(
    "--target-chains",
    "-t",
    default=None,
    help="Comma-separated target chain ids. Default: every other chain.",
)
@click.option("--profile", "-p", default="default", show_default=True, help="Threshold profile name or path.")
@click.option("--json", "json_out", type=click.Path(path_type=Path), help="Write a JSON report here.")
@click.option("--csv", "csv_out", type=click.Path(path_type=Path), help="Write a CSV row here.")
@click.option("--html", "html_out", type=click.Path(path_type=Path), help="Write an HTML report here.")
@click.option("--no-sc", is_flag=True, help="Skip shape complementarity (the slowest metric).")
@click.option("--quiet", "-q", is_flag=True, help="Print only the verdict.")
def score(
    structure: Path,
    confidence: tuple[str, ...],
    refold: Path | None,
    binder_chain: str | None,
    target_chains: str | None,
    profile: str,
    json_out: Path | None,
    csv_out: Path | None,
    html_out: Path | None,
    no_sc: bool,
    quiet: bool,
) -> None:
    """Score a single binder:target complex.

    STRUCTURE is the predicted complex (.pdb / .cif).
    """
    prof = _load_profile(profile)
    try:
        conf_paths = _auto_confidence(structure, confidence)
    except AmbiguousMatchError as exc:
        raise click.ClickException(str(exc)) from exc

    evaluation = evaluate_candidate(
        structure=structure,
        confidence=conf_paths or None,
        refold=refold,
        thresholds=prof.thresholds,
        binder_chain=binder_chain,
        target_chains=target_chains,
        pae_cutoff=prof.pae_cutoff,
        dist_cutoff=prof.dist_cutoff,
        rmsd_align_on=prof.rmsd_align_on,
        compute_sc=not no_sc,
        missing_policy=prof.missing_policy,
        profile=prof.name,
    )

    if quiet:
        click.echo(f"{evaluation.design_id}\t{evaluation.verdict}")
    else:
        click.echo(render_table(evaluation, prof))
        if not conf_paths:
            click.secho(
                "  note: no confidence file found; the PAE-derived metrics "
                "could not be computed. Pass one with --confidence.",
                fg="yellow",
            )

    if json_out:
        click.echo(f"wrote {write_json([evaluation], json_out, prof)}")
    if csv_out:
        click.echo(f"wrote {write_csv([evaluation], csv_out)}")
    if html_out:
        click.echo(f"wrote {write_html([evaluation], html_out, prof)}")

    sys.exit(0 if evaluation.verdict == "PASS" else 1)


# ----------------------------------------------------------------------
@main.command()
@click.argument("directory", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--pattern", default="*.cif", show_default=True, help="Glob for candidate structures.")
@click.option("--binder-chain", "-b", default=None, help="Binder chain id.")
@click.option("--target-chains", "-t", default=None, help="Comma-separated target chain ids.")
@click.option("--profile", "-p", default="default", show_default=True)
@click.option("--refold-dir", type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Directory of refolds named after each candidate.")
@click.option("--out", "-o", type=click.Path(path_type=Path), default=Path("binder_eval"),
              show_default=True, help="Output prefix; writes .csv, .json and .html.")
@click.option("--no-sc", is_flag=True, help="Skip shape complementarity.")
@click.option("--fail-fast", is_flag=True, help="Stop on the first candidate that errors.")
def batch(
    directory: Path,
    pattern: str,
    binder_chain: str | None,
    target_chains: str | None,
    profile: str,
    refold_dir: Path | None,
    out: Path,
    no_sc: bool,
    fail_fast: bool,
) -> None:
    """Score every candidate in DIRECTORY and write a ranked report.

    Exits 2 when any candidate could not be scored (the errors are listed in
    the output and in the JSON and HTML reports), otherwise 0.
    """
    prof = _load_profile(profile)
    candidates = sorted(directory.glob(pattern))
    if not candidates:
        raise click.ClickException(
            f"No files matching {pattern!r} in {directory}. "
            f"Try --pattern '*.pdb'."
        )

    evaluations = []
    errors: list[tuple[Path, str]] = []
    with click.progressbar(candidates, label="scoring") as bar:
        for path in bar:
            try:
                refold = match_refold(path, refold_dir.iterdir()) if refold_dir else None
                evaluations.append(
                    evaluate_candidate(
                        structure=path,
                        confidence=_auto_confidence(path, ()) or None,
                        refold=refold,
                        thresholds=prof.thresholds,
                        binder_chain=binder_chain,
                        target_chains=target_chains,
                        pae_cutoff=prof.pae_cutoff,
                        dist_cutoff=prof.dist_cutoff,
                        rmsd_align_on=prof.rmsd_align_on,
                        compute_sc=not no_sc,
                        missing_policy=prof.missing_policy,
                        profile=prof.name,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - report and continue
                if fail_fast:
                    raise _BatchError(f"{path.name}: {exc}") from exc
                errors.append((path, str(exc)))

    if not evaluations:
        detail = "".join(f"\n  {path.name}: {message}" for path, message in errors)
        raise _BatchError(f"No candidate could be scored.{detail}")

    passing = [e for e in evaluations if e.verdict == "PASS"]
    click.echo("")
    click.echo(f"  {len(passing)} / {len(evaluations)} candidates pass profile '{prof.name}'")
    for ev in sorted(evaluations, key=lambda e: (e.verdict != "PASS", e.design_id)):
        mark = "PASS" if ev.verdict == "PASS" else ev.verdict
        detail = ", ".join(v.spec.key for v in ev.failures)
        click.echo(f"    {mark:<10} {ev.design_id}" + (f"   failed: {detail}" if detail else ""))

    if errors:
        click.echo("")
        click.secho(f"  {len(errors)} candidate(s) could not be scored:", fg="yellow")
        for path, message in errors:
            click.echo(f"    {path.name}: {message}")

    click.echo("")
    click.echo(f"wrote {write_csv(evaluations, out.with_suffix('.csv'))}")
    report_errors = [{"file": str(path), "error": message} for path, message in errors]
    json_path = write_json(evaluations, out.with_suffix(".json"), prof, errors=report_errors)
    click.echo(f"wrote {json_path}")
    html_path = write_html(evaluations, out.with_suffix(".html"), prof, errors=report_errors)
    click.echo(f"wrote {html_path}")

    if errors:
        sys.exit(BATCH_ERROR_EXIT)


# ----------------------------------------------------------------------
@main.command("profiles")
def list_profiles() -> None:
    """List available threshold profiles."""
    found = builtin_profiles()
    if not found:
        click.echo("No profiles found.")
        return
    for name, path in found.items():
        with warnings.catch_warnings():
            # Shadowing is shown per line below, not as a warning per parent.
            warnings.simplefilter("ignore", ProfileShadowWarning)
            prof = load_profile(path)
        active = len(prof.active())
        click.echo(f"  {name:<12} {active:>2}/12 gated   {path}")
        shipped = shipped_profile_shadowed_by(name, path)
        if shipped is not None:
            click.secho(f"               shadows the shipped {shipped}", fg="yellow")
        if prof.description:
            first = " ".join(prof.description.split())
            click.echo(f"               {first[:110]}")


@main.command("metrics")
@click.option("--profile", "-p", default="default", show_default=True)
def describe_metrics(profile: str) -> None:
    """Describe the twelve metrics and the active thresholds."""
    prof = _load_profile(profile)
    for tier in TIERS:
        click.echo("")
        click.secho(f"  {tier.upper()}", bold=True)
        for spec in (m for m in METRICS if m.tier == tier):
            threshold = prof.thresholds.get(spec.key)
            arrow = ">=" if spec.direction == "higher" else "<="
            gate = f"{arrow} {threshold}" if threshold is not None else "not gated"
            click.echo(f"    {spec.label:<28} {gate:<14} [{spec.units}]")
            click.echo(f"      {' '.join(spec.description.split())}")
            click.echo(f"      source: {spec.source}")


if __name__ == "__main__":  # pragma: no cover
    main()
