"""The table where users say which image to use, and what it means.

The table is tab-separated text with one row per candidate image. Users edit it
by hand or in a spreadsheet program. The check command and the jobs both read
it with read_choices and judge a session's rows with decide.
"""
import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Optional

COLUMNS = ("participant_id", "session_id", "filename", "voxel_size_mm", "flag",
           "default", "use", "reviewed")

# Columns where "Yes" and "yes" mean the same.
_ANY_CASE = ("default", "use", "reviewed")


class ChoicesError(ValueError):
    """The table cannot be used."""


@dataclass(frozen=True)
class Decision:
    """What one session's rows ask for."""
    kind: str  # open, default, user, bulk, left_out, changed or invalid
    path: Optional[str]  # image to use, relative to the BIDS folder
    decided_by: str  # "default", "user" or "bulk"
    problem: Optional[str] = None  # why the rows are invalid


def _label(value, prefix, column, line):
    label = value.removeprefix(f"{prefix}-")
    if not re.fullmatch(r"[a-zA-Z0-9]+", label):
        raise ChoicesError(
            f"line {line}: {column} {value!r} is not a label. Write it like "
            f"{prefix}-01, with letters and digits only.")
    return label


def _check_header(header, line):
    if len(header) == 1:
        if "," in header[0] or ";" in header[0]:
            raise ChoicesError(
                f"line {line}: the columns are not separated by tabs. Open the "
                "file and save it as tab-separated text.")
        raise ChoicesError(f"line {line}: the header has no tabs between columns.")
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        raise ChoicesError(f"line {line}: missing columns: {', '.join(missing)}.")
    repeated = [c for c in COLUMNS if header.count(c) > 1]
    if repeated:
        raise ChoicesError(f"line {line}: repeated columns: {', '.join(repeated)}.")


def _numbered_rows(text):
    """``(line number, stripped cells)`` of every line that is not blank.

    A cell never spans lines here. One that does comes from a stray quote
    mark, which would otherwise take the rows after it into that cell.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter="\t", strict=True)
    last = 0  # line where the previous record ended

    def unreadable(reason):
        return ChoicesError(
            f"line {last + 1}: cannot read this line ({reason}). Check for a "
            "quote mark (\") that starts a cell, and remove it.")

    try:
        for cells in reader:
            if reader.line_num > last + 1:
                raise unreadable("a cell runs over several lines")
            last = reader.line_num
            cells = [cell.strip() for cell in cells]
            if any(cells):
                yield last, cells
    except csv.Error as error:
        raise unreadable(error) from error


def read_choices(path):
    """The rows of the table, grouped by session in file order.

    Keys are ``(subject, session)`` labels without prefixes; session is None for
    ``n/a``. Each row is a dict of the COLUMNS. Blank cells stay blank, and
    words that are not allowed are kept for decide to report.
    """
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ChoicesError(
            "the file is not UTF-8 text. Save it as tab-separated UTF-8 "
            "text.") from error

    rows = _numbered_rows(text)
    line, header = next(rows, (None, None))
    if header is None:
        raise ChoicesError("the file is empty.")
    _check_header(header, line)

    table = {}
    for line, cells in rows:
        if len(cells) != len(header):
            raise ChoicesError(
                f"line {line}: {len(cells)} cells, but the header has {len(header)}.")
        values = dict(zip(header, cells))
        row = {column: values[column] for column in COLUMNS}
        for column in _ANY_CASE:
            row[column] = row[column].lower()

        subject = _label(row["participant_id"], "sub", "participant_id", line)
        row["participant_id"] = f"sub-{subject}"
        session = None
        if row["session_id"].lower() not in ("", "n/a"):
            session = _label(row["session_id"], "ses", "session_id", line)
        row["session_id"] = f"ses-{session}" if session else "n/a"

        table.setdefault((subject, session), []).append(row)
    return table


def _candidates_by_name(review):
    """The session's candidates by their path relative to the BIDS folder."""
    # sub-*/[ses-*/]anat/<file>
    depth = 4 if review.session else 3
    return {PurePosixPath(*c.path.parts[-depth:]).as_posix(): c
            for c in review.candidates}


def decide(rows, review):
    """The Decision for one session, from its table rows and its SessionReview.

    Only the review's candidates can be chosen. No file is read.
    """
    session = f"sub-{review.subject}"
    if review.session:
        session += f" ses-{review.session}"

    def invalid(problem):
        return Decision("invalid", None, "default", f"{session}: {problem}")

    for row in rows:
        if row["use"] not in ("yes", "no", "", "n/a"):
            return invalid(f"the use column says {row['use']!r}. Write yes or no.")
        if row["reviewed"] not in ("yes", "no", "bulk", "changed", "", "n/a"):
            return invalid(
                f"the reviewed column says {row['reviewed']!r}. Write yes or no.")

    marked = [row for row in rows if row["use"] == "yes"]
    reviewed = {row["reviewed"] for row in rows}

    if len(marked) > 1:
        names = ", ".join(repr(row["filename"]) for row in marked)
        return invalid(f"use is yes on {len(marked)} rows ({names}). "
                       "Keep yes on one row only.")
    if not marked:
        if "yes" in reviewed:
            return Decision("left_out", None, "user")
        return Decision("open", None, "default")

    value = marked[0]["filename"]
    name = PurePosixPath(value).as_posix()  # drops a leading "./"
    candidate = _candidates_by_name(review).get(name)
    if candidate is None:
        return invalid(f"use is yes for {value!r}, which is not an image of this "
                       "session. Move the yes to one of this session's images.")
    if candidate.status == "too_coarse":
        return invalid(f"the voxels of {value!r} are too large. Choose another "
                       "image, or raise --max-voxel-size.")
    if candidate.status == "unreadable":
        return invalid(f"{value!r} is damaged and cannot be read. Choose another "
                       "image or replace the file.")

    if "yes" in reviewed:
        kind, decided_by = "user", "user"
    elif "changed" in reviewed:
        kind, decided_by = "changed", "user"
    elif marked[0]["default"] != "yes":
        kind, decided_by = "user", "user"
    elif "bulk" in reviewed:
        kind, decided_by = "bulk", "bulk"
    else:
        kind, decided_by = "default", "default"
    return Decision(kind, name, decided_by)
