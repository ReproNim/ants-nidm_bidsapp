"""The --check-inputs command: find sessions with an unclear image choice.

It writes the choices table, the picture page and a summary to
``<output_dir>/input_check/``. It reads file names and headers (and whole
images only to draw pictures), so it needs no GPU.
"""
import shlex
from collections import Counter
from pathlib import Path

from .input_choices import (
    ChoicesError, candidates_by_name, decide, judge_cells, merge_choices, read_choices,
    removed_when_gone, session_name, write_choices)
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


def _download_commands(reviews, decisions, waiting):
    """One `datalad get` command per subject, for the images still needed.

    That is every image not downloaded of a session that waits for a decision,
    and the chosen image of a session that is decided.
    """
    files = {}
    for review in reviews:
        key = (review.subject, review.session)
        candidates = candidates_by_name(review)
        if key in waiting:
            wanted = candidates
        elif key in decisions and decisions[key].path:
            wanted = [decisions[key].path]
        else:
            continue
        files.setdefault(review.subject, []).extend(
            name for name in wanted if candidates[name].status == "not_downloaded")
    return ["datalad get " + " ".join(shlex.quote(name) for name in sorted(names))
            for names in files.values() if names]


def _next_steps(waiting, mistaken, no_usable_image, absent):
    give_table = ("Give the jobs the table: add --input-choices <path to "
                  "input_choices.tsv> to their command.")
    lines = []
    if waiting:
        needs = "session still needs" if waiting == 1 else "sessions still need"
        lines += [
            f"{waiting} {needs} a decision. The check ends with exit status 3 "
            "while any do.",
            "1. Open index.html to compare the images.",
            "2. Edit input_choices.tsv:",
            "   - To use the default: set reviewed to yes on that session's rows.",
            "   - To use another image: move the yes in the use column to its row "
            "and set reviewed to yes on that row.",
            "   - To leave a session out: set use to no on all its rows and "
            "reviewed to yes.",
            "   - If reviewed says changed, check which image is marked, then set "
            "reviewed to yes on the marked image's row.",
            "   - In a session with no image marked, setting reviewed to yes on "
            "its rows leaves it out."]
        if no_usable_image:
            lines.append("A session with no usable image can be left out, or fix "
                         "its images and run the check again.")
        lines += ["3. Run the check again.", f"4. {give_table}"]
    if mistaken:
        lines.append(
            "Rows of other subjects have mistakes. Run the check without "
            "--participant-label to see them, correct input_choices.tsv and run "
            "it again. The check ends with exit status 3 until then.")
    if absent:
        lines.append(
            "Some rows match no session of the dataset. Correct or delete the "
            f"rows of {', '.join(absent)} in input_choices.tsv, or restore the "
            "session's folder, then run the check again. The check ends with exit "
            "status 3 until then.")
    return lines or [
        "No session needs a decision. The check ended with exit status 0.",
        "input_choices.tsv records the choices, and index.html shows the "
        "images of the sessions in it.", give_table]


def _has_anat(bids_dir, subject, session):
    """Whether the dataset has this session, without reading any image."""
    folder = bids_dir / f"sub-{subject}"
    if session:
        folder /= f"ses-{session}"
    return (folder / "anat").is_dir()


def _summary(bids_dir, reviews, without_anat, table, decisions, subject, messages):
    """The text of summary.txt, and whether the user still has something to do."""
    by_key = {(review.subject, review.session): review for review in reviews}
    kinds, waiting = Counter(), []
    others, mistaken = 0, 0  # sessions of subjects not checked this run
    absent = []  # sessions of the table that the dataset does not have
    for key, rows in table.items():
        if key not in by_key:
            if subject is None or key[0] == subject:
                absent.append(session_name(*key))
                continue
            if not _has_anat(bids_dir, *key):
                # A full check removes the other rows of a missing session.
                if not removed_when_gone(rows):
                    absent.append(session_name(*key))
                continue
            kind, _ = judge_cells(rows)
            mistaken += kind == "invalid"
            others += kind in ("open", "changed", "default")
            continue
        kind = _kind(rows, decisions[key], by_key[key])
        kinds[kind] += 1
        if kind in ("open", "changed"):
            waiting.append(key)

    flags = Counter(flag for review in reviews for flag in review.flags)
    only_acq = sum("only_acq" in review.flags and not review.needs_decision
                   and (review.subject, review.session) not in waiting
                   for review in reviews)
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
        "Sessions whose only usable image has an acq- label (no decision needed): "
        f"{only_acq}",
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
    if mistaken:
        lines.append("Sessions of other subjects with mistakes in their rows: "
                     f"{mistaken}")
    if absent:
        lines.append("Sessions in the table that match no session of the dataset: "
                     f"{len(absent)} ({', '.join(absent)})")

    lines += ["", "What to do next"]
    lines += _next_steps(len(waiting) + others, mistaken, any(
        "no_usable_image" in by_key[key].flags for key in waiting), absent)

    commands = _download_commands(reviews, decisions, waiting)
    if commands:
        lines += ["", "Some images are not downloaded. Run these in the BIDS "
                  "folder, then run the check again:",
                  *(f"  {command}" for command in commands)]
    if messages:
        lines += ["", "About your earlier choices:", *messages]
    return "\n".join(lines) + "\n", bool(waiting or others or mistaken or absent)


def run_input_check(args, logger):
    """Check the dataset, or one subject, and return the exit status."""
    bids_dir = Path(args.bids_dir)
    check_dir = Path(args.output_dir) / "input_check"
    table_path = check_dir / "input_choices.tsv"
    subject = args.participant_label
    if subject is not None:
        subject = subject.removeprefix("sub-")

    # git-annex leaves a link without content for a file that is not downloaded.
    # It is not a missing table: a new one would replace the choices in it.
    if table_path.is_symlink() and not table_path.exists():
        logger.error(f"{table_path} is a link without content. Run datalad get on "
                     "it, then run the check again. Nothing was written.")
        return ERROR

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

    # If something fails from here on, an old summary must not stay: it could
    # say that nothing is left to decide.
    (check_dir / "summary.txt").unlink(missing_ok=True)
    backup = write_choices(table_path, table)
    if backup:
        logger.info(f"The previous table was copied to {backup.name}")
    write_page(check_dir, table, reviews, bids_dir=bids_dir,
               pictures=not args.no_pictures, subject=subject)
    summary, waiting = _summary(
        bids_dir, reviews, without_anat, table, decisions, subject, messages)
    (check_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="", flush=True)
    logger.info(f"The table, page and summary are in {check_dir}")
    return NEEDS_DECISION if waiting else NOTHING_TO_DECIDE
