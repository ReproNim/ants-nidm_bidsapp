"""The table where users say which image to use: reading, judging, writing.

The table is tab-separated text with one row per candidate image. Users edit it
by hand or in a spreadsheet program. The check command and the jobs both read
it with read_choices and judge a session's rows with decide.
"""
import csv
import io
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from itertools import count
from pathlib import Path, PurePosixPath
from typing import Optional

from natsort import natsorted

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
    words that are not allowed are kept for decide to report. A filename that
    is not in the folder of its row's ids makes the table unusable, because it
    cannot be said which session the row means.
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

    table, misplaced = {}, []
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

        if row["filename"].lower() not in ("", "n/a"):
            folder = [f"sub-{subject}", *([f"ses-{session}"] if session else []),
                      "anat"]
            if list(PurePosixPath(row["filename"]).parts[:-1]) != folder:
                misplaced.append(
                    f"line {line}: filename {row['filename']!r} is not in "
                    f"{'/'.join(folder)}/, the folder for participant_id "
                    f"{values['participant_id']!r} and session_id "
                    f"{values['session_id']!r}.")

        table.setdefault((subject, session), []).append(row)
    if misplaced:
        raise ChoicesError(" ".join([
            *misplaced,
            "Write the ids with sub- and ses-, as in the folder names. "
            "Spreadsheet programs drop leading zeros from ids such as 0051456."]))
    return table


def session_name(subject, session):
    return f"sub-{subject}" + (f" ses-{session}" if session else "")


def clean_name(filename):
    """The filename cell without a leading "./" and the like."""
    return PurePosixPath(filename).as_posix()


def candidates_by_name(review):
    """The session's candidates by their path relative to the BIDS folder."""
    # sub-*/[ses-*/]anat/<file>
    depth = 4 if review.session else 3
    return {PurePosixPath(*c.path.parts[-depth:]).as_posix(): c
            for c in review.candidates}


def judge_cells(rows):
    """``(kind, problem)`` of one session's rows, as far as the cells alone tell.

    ``kind`` is a Decision kind, and ``problem`` says why it is "invalid". No
    dataset is needed, so this cannot say whether the marked image is usable.
    decide adds that.
    """
    for row in rows:
        if row["use"] not in ("yes", "no", "", "n/a"):
            return "invalid", f"the use column says {row['use']!r}. Write yes or no."
        if row["reviewed"] not in ("yes", "no", "bulk", "changed", "", "n/a"):
            return "invalid", (f"the reviewed column says {row['reviewed']!r}. "
                               "Write yes or no.")

    marked = [row for row in rows if row["use"] == "yes"]
    reviewed = {row["reviewed"] for row in rows}

    if len(marked) > 1:
        names = ", ".join(repr(row["filename"]) for row in marked)
        return "invalid", (f"use is yes on {len(marked)} rows ({names}). "
                           "Keep yes on one row only.")
    if not marked:
        return ("left_out" if "yes" in reviewed else "open"), None
    if marked[0]["reviewed"] == "yes":
        return "user", None
    others = [repr(row["filename"]) for row in rows if row["reviewed"] == "yes"]
    if others:
        name = repr(marked[0]["filename"])
        return "invalid", (
            f"use is yes for {name}, but reviewed is yes only on "
            f"{', '.join(others)}. Move the yes in the use column to "
            f"{others[0] if len(others) == 1 else 'one of these'}, or set "
            f"reviewed to yes on the row of {name}.")
    if "changed" in reviewed:
        return "changed", None
    if marked[0]["default"] != "yes":
        return "user", None
    return ("bulk" if "bulk" in reviewed else "default"), None


def decide(rows, review):
    """The Decision for one session, from its table rows and its SessionReview.

    Only the review's candidates can be chosen. No file is read.
    """
    session = session_name(review.subject, review.session)

    def invalid(problem):
        return Decision("invalid", None, "default", f"{session}: {problem}")

    kind, problem = judge_cells(rows)
    if kind == "invalid":
        return invalid(problem)
    if kind == "left_out":
        return Decision(kind, None, "user")
    if kind == "open":
        return Decision(kind, None, "default")

    value = next(row["filename"] for row in rows if row["use"] == "yes")
    name = clean_name(value)
    candidate = candidates_by_name(review).get(name)
    if candidate is None:
        return invalid(f"use is yes for {value!r}, which is not an image of this "
                       "session. Move the yes to one of this session's images.")
    if candidate.status == "too_coarse":
        return invalid(f"the voxels of {value!r} are too large. Choose another "
                       "image, or raise --max-voxel-size.")
    if candidate.status == "unreadable":
        return invalid(f"{value!r} is damaged and cannot be read. Choose another "
                       "image or replace the file.")

    decided_by = {"bulk": "bulk", "default": "default"}.get(kind, "user")
    return Decision(kind, name, decided_by)


def _files(review):
    """The files a session's rows are about: its images, or "n/a" if none."""
    return candidates_by_name(review) or {"n/a": None}


def _fresh_rows(review):
    """The rows the check writes for a session nobody has edited, by filename."""
    rows = {}
    for name, candidate in _files(review).items():
        is_default = candidate is not None and candidate.path == review.default
        voxel = candidate.voxel_size if candidate else None
        rows[name] = {
            "participant_id": f"sub-{review.subject}",
            "session_id": f"ses-{review.session}" if review.session else "n/a",
            "filename": name,
            "voxel_size_mm": " x ".join(f"{v:g}" for v in voxel) if voxel else "n/a",
            "flag": ",".join(review.flags) or "n/a",
            "default": "yes" if is_default else "no",
            # A damaged default cannot be used, so nothing is marked.
            "use": "yes" if is_default and candidate.status != "unreadable" else "no",
            "reviewed": "no",
        }
    return rows


def _written_by_check(row):
    """A row added by hand has a blank default cell until a run fills it in."""
    return row["default"] in ("yes", "no")


def _untouched(rows, review):
    """Whether the rows are still as the check writes them.

    ``review`` is None for a session the dataset does not have. Rows of such a
    session that were only accepted in bulk count too: nobody chose them one by
    one.
    """
    unedited = ("no", "", "n/a") if review else ("no", "", "n/a", "bulk")
    for row in rows:
        if (not _written_by_check(row) or row["use"] not in ("yes", "no", "", "n/a")
                or row["reviewed"] not in unedited):
            return False
    defaults = [row for row in rows if row["default"] == "yes"]
    # Without a default row, the default's row may have been deleted by hand.
    if len(defaults) > 1 or not (
            defaults or all("no_usable_image" in row["flag"] for row in rows)):
        return False
    marks = [row["use"] == "yes" for row in rows]
    if marks == [row["default"] == "yes" for row in rows]:
        return True
    # The check marks nothing when the default image is damaged.
    # Bulk only goes on a marked session, so without a mark the user removed it.
    if any(marks) or any(row["reviewed"] == "bulk" for row in rows):
        return False
    if review is None:
        return any("unreadable" in row["flag"] for row in defaults)
    candidates = candidates_by_name(review)
    damaged = (candidates.get(clean_name(row["filename"])) for row in defaults)
    return any(c is not None and c.status == "unreadable" for c in damaged)


def removed_when_gone(rows):
    """Whether a check removes these rows once their session is gone."""
    return _untouched(rows, None)


def _changed_message(review, old_rows, new_rows, reason):
    marked = [row["filename"] for row in old_rows if row["use"] == "yes"]
    if marked:
        earlier = f"The earlier choice was {', '.join(marked)}."
    elif any(row["reviewed"] == "yes" for row in old_rows):
        earlier = "The earlier choice was to leave the session out."
    elif any(row["reviewed"] == "changed" for row in old_rows):
        earlier = "An earlier change was not confirmed yet."
    else:
        earlier = "No image was chosen before."
    if any(row["use"] == "yes" for row in new_rows):
        todo = ("To confirm the marked image, set reviewed to yes on its row. To "
                "use another image, move the yes in the use column to it and set "
                "reviewed to yes on that row.")
    else:
        todo = ("To use an image, write yes in its use column and set reviewed "
                "to yes on that row. To leave the session out, only set reviewed "
                "to yes on the session's rows.")
    return (f"{session_name(review.subject, review.session)}: {reason} "
            f"{earlier} {todo}")


def _merge_session(rows, review):
    """The new rows of one session, and a message if it has to be confirmed."""
    fresh = _fresh_rows(review)
    if not rows or _untouched(rows, review):
        return (list(fresh.values()) if review.needs_decision else []), None

    known, unknown, file_gone = {}, [], False
    for row in rows:
        name = clean_name(row["filename"])
        if name in fresh:
            known.setdefault(name, []).append(dict(row))
        elif _written_by_check(row):
            file_gone = True
        else:
            unknown.append(dict(row))
    new_rows = []
    for name, row in fresh.items():
        if name in known:
            new_rows += known[name]
        elif name != "n/a" or file_gone:
            new_rows.append(dict(row, use="no"))
    new_rows += unknown

    before = decide(rows, review).kind
    # A session with only hand-added rows was never checked, so nothing changed.
    reason = None
    if any(_written_by_check(row) for row in rows):
        words = {row["reviewed"] for row in rows}
        old_default = {clean_name(r["filename"]) for r in rows if r["default"] == "yes"}
        new_default = {n for n, r in fresh.items() if r["default"] == "yes"}
        if file_gone or set(known) != set(fresh):
            reason = "the list of images changed."
        elif ("bulk" in words and "yes" not in words
              and old_default and old_default != new_default):
            reason = "the default image changed."
        elif before == "open" and old_default and not new_default:
            # Without a mark or a default, the rows would look untouched.
            reason = "the default image changed."

    for row in new_rows:
        now = fresh.get(clean_name(row["filename"]))
        # Invalid rows stay as typed, so a hand-added row is left alone there.
        if now and (_written_by_check(row) or before != "invalid"):
            row.update(voxel_size_mm=now["voxel_size_mm"], flag=now["flag"])
            # A new default could hide which mark the user moved.
            if before != "invalid":
                row["default"] = now["default"]
        if reason:
            row["reviewed"] = "changed"
        elif before in ("user", "left_out"):
            # The default cells may no longer show that this was a choice.
            row["reviewed"] = "yes"

    message = _changed_message(review, rows, new_rows, reason) if reason else None
    return new_rows, message


def merge_choices(reviews, old, *, subject=None, accept_default=False):
    """The new table and messages for the user, keeping the user's edits.

    ``reviews`` are the SessionReviews of the dataset, or of ``subject`` only,
    and ``old`` is the previous table as read_choices returns it. With
    ``accept_default``, sessions nobody has decided on are marked "bulk".
    Rows of a session that was not found are removed if nobody has edited
    them or they were only accepted in bulk, and kept as typed otherwise. No
    file is read or written.
    """
    table = {key: [dict(row) for row in rows] for key, rows in old.items()
             if subject is not None and key[0] != subject}
    messages = []
    reviewed_keys = {(review.subject, review.session) for review in reviews}
    for key, rows in old.items():
        if key in reviewed_keys or key in table:
            continue
        if removed_when_gone(rows):
            messages.append(f"{session_name(*key)}: this session has no anat "
                            "folder any more, so its rows were removed.")
        else:
            table[key] = [dict(row) for row in rows]

    for review in reviews:
        key = (review.subject, review.session)
        rows, message = _merge_session(old.get(key, []), review)
        if message:
            messages.append(message)
        if (accept_default and _untouched(rows, review)
                and any(row["use"] == "yes" for row in rows)):
            for row in rows:
                row["reviewed"] = "bulk"
        if rows:
            table[key] = rows

    order = natsorted(table, key=lambda key: (key[0], key[1] or ""))
    return {key: table[key] for key in order}, messages


def _table_text(table):
    out = io.StringIO(newline="")
    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
    writer.writerow(COLUMNS)
    for key, rows in table.items():
        for row in rows:
            cells = [row[column] for column in COLUMNS]
            if any("\n" in cell or "\r" in cell for cell in cells):
                raise ChoicesError(
                    f"{session_name(*key)}: a cell has a line break. Remove it.")
            writer.writerow(cells)
    return out.getvalue()


def _back_up(path):
    """Copy the table to a new file named with the time, and return its path."""
    stem = f"{path.stem}_{datetime.now():%Y%m%d-%H%M%S}"
    content = path.read_bytes()
    for number in count(1):
        suffix = f"-{number}" if number > 1 else ""
        backup = path.with_name(f"{stem}{suffix}{path.suffix}")
        try:
            with open(backup, "xb") as file:
                file.write(content)
            return backup
        except FileExistsError:
            continue


def write_choices(path, table):
    """Write the table, keeping a copy of the file it replaces.

    Returns the path of that copy, or None if there was no file. The table is
    replaced in one step, so a failed write leaves the old one.
    """
    path = Path(path)
    data = _table_text(table).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = _back_up(path) if path.exists() else None
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        if backup:
            shutil.copymode(path, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return backup
