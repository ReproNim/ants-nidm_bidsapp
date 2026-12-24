"""The --check-inputs command: find sessions with an unclear image choice.

It writes the choices table, the picture page and a summary to
``<output_dir>/input_check/``. It reads file names and headers (and whole
images only to draw pictures), so it needs no GPU.
"""
import shlex
from collections import Counter
from pathlib import Path

from .input_choices import (
    ChoicesError, candidates_by_name, decide, merge_choices, read_choices,
    write_choices)
from .input_page import write_page
from .input_review import BLOCKING, review_dataset

# Exit status.
NOTHING_TO_DECIDE, ERROR, NEEDS_DECISION = 0, 1, 3

_FLAG_TEXT = {
    "several_runs": "with several runs of the same scan",
    "several_variants": "with several versions of the scan",
    "contrast": "where the default image has a contrast agent label (ce-)",
    "odd_dimensions": "where the default image may not show a whole head",
    "unreadable": "with a damaged image",
    "no_usable_image": "with no usable image",
}

# What the summary calls each kind of decision, in the order it lists them.
_KIND_TEXT = {
    "open": "no choice yet",
    "changed": "changed since an earlier check",
    "user": "you chose an image",
    "left_out": "left out",
    "bulk": "default accepted for the whole dataset",
    "default": "default, no decision needed",
}


def _count(number, noun):
    return f"{number} {noun}" + ("" if number == 1 else "s")


def _kind(rows, decision, review):
    """What to count the session as. "open" and "changed" wait for the user."""
    kind = decision.kind
    if kind == "default" and review.needs_decision:
        kind = "open"
    # A change with no image marked is still a change to confirm.
    if kind == "open" and any(row["reviewed"] == "changed" for row in rows):
        kind = "changed"
    return kind


def _waits_by_cells(rows):
    """Whether a session that was not checked this run still waits for the user.

    The cells are read in the order decide reads them, so both checks agree.
    """
    reviewed = {row["reviewed"] for row in rows}
    if "yes" in reviewed:
        return False
    if "changed" in reviewed:
        return True
    marked = [row for row in rows if row["use"] == "yes"]
    if not marked:
        return True
    if any(row["default"] != "yes" for row in marked):
        return False
    return "bulk" not in reviewed


def _download_commands(reviews):
    """One `datalad get` command per subject with images not downloaded."""
    files = {}
    for review in reviews:
        files.setdefault(review.subject, []).extend(
            name for name, candidate in candidates_by_name(review).items()
            if candidate.status == "not_downloaded")
    return ["datalad get " + " ".join(shlex.quote(name) for name in sorted(names))
            for names in files.values() if names]


def _next_steps(waiting, no_usable_image):
    if not waiting:
        return [
            "No session needs a decision. The check ended with exit status 0.",
            "input_choices.tsv records the choices, and index.html shows the "
            "images of the sessions in it."]
    needs = "session still needs" if waiting == 1 else "sessions still need"
    lines = [
        f"{waiting} {needs} a decision. The check ends with exit status 3 while "
        "any do.",
        "1. Open index.html to compare the images.",
        "2. Edit input_choices.tsv:",
        "   - To use the default: set reviewed to yes on that session's rows.",
        "   - To use another image: move the yes in the use column to its row.",
        "   - To leave a session out: set use to no on all its rows and reviewed "
        "to yes.",
        "   - If reviewed says changed, check which image is marked, then set it "
        "to yes as well.",
        "   - In a session with no image marked, setting reviewed to yes leaves "
        "it out.",
        "3. Run the check again."]
    if no_usable_image:
        lines.append("A session with no usable image can be left out, or fix its "
                     "images and run the check again.")
    return lines


def _summary(reviews, without_anat, table, decisions, subject, messages):
    """The text of summary.txt, and whether any session waits for the user."""
    by_key = {(review.subject, review.session): review for review in reviews}
    kinds, waiting, others = Counter(), [], 0
    for key, rows in table.items():
        if key not in by_key:
            others += _waits_by_cells(rows)
            continue
        kind = _kind(rows, decisions[key], by_key[key])
        kinds[kind] += 1
        if kind in ("open", "changed"):
            waiting.append(key)

    flags = Counter(flag for review in reviews for flag in review.flags)
    not_checked = sum(
        not review.needs_decision
        and any(c.status == "not_downloaded" for c in review.candidates)
        for review in reviews)

    lines = ["Input check", ""]
    if subject is not None:
        lines.append(f"Only sub-{subject} was checked.")
    lines.append(f"Sessions checked: {len(reviews)}")
    flagged = [f"  {flags[f]} {_FLAG_TEXT[f]} ({f})" for f in BLOCKING if flags[f]]
    if flagged:
        lines += ["Unclear sessions, by reason (a session can have several "
                  "reasons):", *flagged]
    lines += [
        "Sessions whose only image has an acq- label (no decision needed): "
        f"{flags['only_acq']}",
        "Other sessions with images not downloaded, so voxel size not checked: "
        f"{not_checked}",
        f"Sessions without an anat folder: {len(without_anat)}"
        + (f" ({', '.join(without_anat)})" if without_anat else "")]
    if kinds:
        lines += ["", "Decisions so far:"]
        lines += [f"  {text}: {kinds[kind]}"
                  for kind, text in _KIND_TEXT.items() if kinds[kind]]
    if others:
        lines.append("Sessions of other subjects still waiting for a decision: "
                     f"{others}")

    lines += ["", "What to do next"]
    total = len(waiting) + others
    lines += _next_steps(total, any(
        "no_usable_image" in by_key[key].flags for key in waiting))

    commands = _download_commands(
        [r for key, r in by_key.items() if r.needs_decision or key in waiting])
    if commands:
        lines += ["", "Some images are not downloaded. Run these in the BIDS "
                  "folder, then run the check again:",
                  *(f"  {command}" for command in commands)]
    if messages:
        lines += ["", "About your earlier choices:", *messages]
    return "\n".join(lines) + "\n", total > 0


def run_input_check(args, logger):
    """Check the dataset, or one subject, and return the exit status."""
    bids_dir = Path(args.bids_dir)
    check_dir = Path(args.output_dir) / "input_check"
    table_path = check_dir / "input_choices.tsv"
    subject = args.participant_label
    if subject is not None:
        subject = subject.removeprefix("sub-")

    try:
        old = read_choices(table_path) if table_path.exists() else {}
    except ChoicesError as error:
        logger.error(f"{table_path}: {error} The table was left as it was.")
        return ERROR

    reviews, without_anat = [], []
    if bids_dir.is_dir():
        reviews, without_anat = review_dataset(
            bids_dir, subject, suffix=args.modality,
            max_voxel_size=args.max_voxel_size)
    if not reviews and not without_anat:
        logger.error(f"No sub-* folder in {bids_dir}" if subject is None
                     else f"Subject sub-{subject} not found in {bids_dir}")
        return ERROR

    table, messages = merge_choices(
        reviews, old, subject=subject, accept_default=args.accept_default_inputs)
    for message in messages:
        logger.warning(message)

    decisions = {
        (review.subject, review.session):
            decide(table[review.subject, review.session], review)
        for review in reviews if (review.subject, review.session) in table}
    problems = [d.problem for d in decisions.values() if d.kind == "invalid"]
    if problems:
        for problem in problems:
            logger.error(problem)
        logger.error(f"{table_path} was left as it was. Correct these rows and run "
                     "the check again.")
        return ERROR

    backup = write_choices(table_path, table)
    if backup:
        logger.info(f"The previous table was copied to {backup.name}")
    write_page(check_dir, table, reviews, bids_dir=bids_dir,
               pictures=not args.no_pictures, subject=subject)
    summary, waiting = _summary(
        reviews, without_anat, table, decisions, subject, messages)
    (check_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="", flush=True)
    logger.info(f"The table, page and summary are in {check_dir}")
    return NEEDS_DECISION if waiting else NOTHING_TO_DECIDE
