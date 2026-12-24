"""What one job does with its session: the image, the warnings, or the stop.

The job reviews its own session, as the check does, and reads that session's
rows of the choices table if one was given. Nothing here runs a segmentation.
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .input_choices import candidates_by_name, clean_name, decide, session_name
from .inputs import AnatChoice, bids_relative

_NOBODY_CHOSE = ", and no choice was given."
_BULK = ". The default was accepted for the whole dataset at once."
_README_POINTER = 'To choose, see "Choosing the input image" in the README.'


@dataclass(frozen=True)
class JobInput:
    """The input of one job."""
    choice: AnatChoice
    decided_by: str  # "default", "user" or "bulk"
    flags: tuple  # the session's flags, as in the check
    warnings: list  # sentences for input_warnings.txt
    left_out: bool = False
    problem: Optional[str] = None  # why the job cannot segment
    stale_default: bool = False  # the table's default is no longer the default


def _choice(review, marked, decided_by):
    """The review's AnatChoice, or the same with the ``marked`` image chosen."""
    choice = review.choice
    if marked is None:
        return choice
    not_downloaded = choice.not_downloaded
    # An image the table names is the only one this job needs to have.
    if decided_by == "user" or marked != review.default:
        not_downloaded = tuple(p for p in not_downloaded if p == marked)
    return choice._replace(
        chosen=marked,
        not_used=[p for p in (choice.chosen, *choice.not_used) if p != marked],
        not_downloaded=not_downloaded)


def _flag_causes(review, bids_dir):
    """One phrase for each flag that says why the default may not be the best."""
    causes = []
    if "several_runs" in review.flags:
        causes.append(f"{len(review.tied)} T1w images differ only in their run number")
    if "several_variants" in review.flags:
        causes.append(f"{len(review.tied)} T1w images rank the same, and only the "
                      "run number or file name separates them")
    if "contrast" in review.flags:
        causes.append("the image used has a contrast agent label (ce-)")
    if "odd_dimensions" in review.flags:
        (default,) = [c for c in review.candidates if c.path == review.default]
        size = " x ".join(f"{v:g}" for v in default.extent)
        causes.append(f"the image used measures {size} mm, outside 100 to 400 mm")
    if "unreadable" in review.flags:
        names = ", ".join(bids_relative(c.path, bids_dir) for c in review.candidates
                          if c.status == "unreadable")
        causes.append(f"these images have a header that cannot be read: {names}")
    return causes


def resolve_job_input(review, rows, bids_dir):
    """The JobInput of one session.

    ``review`` is the session's SessionReview. ``rows`` are its rows in the
    choices table, or None if there is no table or it has no row for it.
    """
    session = session_name(review.subject, review.session)
    by_name = candidates_by_name(review)
    decision = decide(rows, review) if rows else None
    # With no image that could be marked, unmarked rows ask for nothing: the
    # job goes on as without a table, and fails where it would without one.
    if (decision and decision.kind == "open"
            and not any(c.status in ("ok", "not_downloaded") for c in review.candidates)):
        rows = decision = None
    kind = decision.kind if decision else "default"
    decided_by = decision.decided_by if decision else "default"

    unlisted_warnings = []
    if rows:
        listed = {clean_name(row["filename"]) for row in rows}
        unlisted = ", ".join(name for name in by_name if name not in listed)
        if unlisted:
            unlisted_warnings.append(
                "The folder holds images the choices table does not list: "
                f"{unlisted}. Run --check-inputs again.")

    def job(marked=None, warnings=(), **outcome):
        return JobInput(_choice(review, marked, decided_by), decided_by,
                        review.flags, list(warnings), **outcome)

    if kind == "invalid":
        return job(problem=decision.problem)
    if kind == "open":
        return job(problem=(
            f"{session}: the choices table is unfinished for this session, no "
            "image is marked. Write yes in the use column of one row, or leave "
            "the session out by setting reviewed to yes on its rows."))
    if kind == "left_out":
        return job(warnings=unlisted_warnings, left_out=True)

    marked = by_name[decision.path].path if decision and decision.path else None
    stale = (decided_by != "user" and marked is not None
             and marked != review.default)
    ending = _BULK if decided_by == "bulk" else _NOBODY_CHOSE
    if kind == "changed":
        warnings = ["this session changed after the choice in the table was "
                    "made, and the choice was not confirmed."]
    elif stale:
        warnings = ["this session changed after the choices table was made" + ending]
    elif decided_by != "user":
        warnings = [cause + ending for cause in _flag_causes(review, bids_dir)]
    else:
        warnings = []
    return job(marked, warnings + unlisted_warnings, stale_default=stale)


def _run_number(path):
    match = re.search(r"_run-([0-9]+)_", path.name)
    return int(match.group(1)) if match else None


def _run_order(path):
    """The run number as the default rule counts it: 0 for a file without one."""
    return _run_number(path) or 0


def _short_names(paths, bids_dir):
    """``run-N`` for each image if only the run number tells them apart."""
    stems = {re.sub(r"_run-[0-9]+(?=_)", "", p.name) for p in paths}
    if len(stems) == 1 and all(_run_number(p) is not None for p in paths):
        return {p: re.search(r"run-[0-9]+", p.name).group() for p in paths}
    return {p: bids_relative(p, bids_dir) for p in paths}


def warning_text(label, job_input, bids_dir):
    """The content of input_warnings.txt for a JobInput that has warnings.

    ``label`` names the session, like ``sub-01 ses-2``.
    """
    choice = job_input.choice
    used = choice.chosen
    others = sorted([*choice.not_used, *(p for p, _ in choice.too_coarse)],
                    key=lambda p: (_run_order(p), p.name))
    names = _short_names([used, *others], bids_dir)

    lines = [f"WARNING {label}: {warning}" for warning in job_input.warnings]
    if job_input.decided_by == "user":
        lines.append(f"Used {names[used]} (marked in the choices table).")
    else:
        lowest = ("several_runs" in job_input.flags
                  and all(_run_order(used) <= _run_order(p) for p in others))
        why = ("the default in the choices table" if job_input.stale_default
               else "default, lowest run" if lowest else "default")
        lines.append(f"Used {names[used]} ({why}). This is not a quality judgment.")
    if others:
        lines.append(f"Not used: {', '.join(names[p] for p in others)}.")
    lines.append(_README_POINTER)
    return "\n".join(lines) + "\n"


def earlier_outputs(subject_dir):
    """The files an earlier segmentation of this session left in ``subject_dir``."""
    subject_dir = Path(subject_dir)
    found = [path for folder in ("anat", "stats")
             for path in (subject_dir / folder).rglob("*")]
    found += [subject_dir / name for name in ("nidm.ttl", "ants_cde.ttl")]
    # A link counts even without content, as in a git-annex dataset.
    return sorted(p for p in found if p.is_file() or p.is_symlink())
