"""The table where users say which image to use."""
import datetime
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.antspy.input_choices import (  # noqa: E402
    COLUMNS, ChoicesError, Decision, decide, merge_choices, read_choices,
    write_choices)
from src.antspy.input_review import Candidate, SessionReview  # noqa: E402

RUN1 = "sub-01/ses-1/anat/sub-01_ses-1_run-1_T1w.nii.gz"
RUN2 = "sub-01/ses-1/anat/sub-01_ses-1_run-2_T1w.nii.gz"


def _review(session="1", **status):
    """A session with run-1 (the default) and run-2; status sets them by name."""
    folder = Path("/data/bids/sub-01")
    if session:
        folder = folder / f"ses-{session}"
    prefix = "sub-01" + (f"_ses-{session}" if session else "")
    candidates = tuple(
        Candidate(folder / "anat" / f"{prefix}_run-{n}_T1w.nii.gz",
                  status.get(f"run{n}", "ok"))
        for n in (1, 2))
    return SessionReview("01", session, candidates, candidates[0].path,
                         tuple(c.path for c in candidates), ("several_runs",))


def _row(filename, default="no", use="no", reviewed="no"):
    return dict(zip(COLUMNS, ("sub-01", "ses-1", filename, "1 x 1 x 1",
                              "several_runs", default, use, reviewed)))


def _rows(use1="yes", use2="no", reviewed1="no", reviewed2="no"):
    return [_row(RUN1, "yes", use1, reviewed1), _row(RUN2, "no", use2, reviewed2)]


@pytest.mark.parametrize("rows, expected", [
    pytest.param(_rows(), ("default", RUN1, "default"), id="untouched"),
    pytest.param(_rows(reviewed1="", reviewed2="n/a", use2="n/a"),
                 ("default", RUN1, "default"), id="blank-counts-as-no"),
    pytest.param(_rows(use1="no"), ("open", None, "default"), id="no-use"),
    pytest.param(_rows(use1="no", reviewed1="changed"),
                 ("open", None, "default"), id="chosen-image-gone"),
    pytest.param(_rows(use1="no", reviewed2="yes"),
                 ("left_out", None, "user"), id="left-out"),
    pytest.param(_rows(reviewed1="yes"), ("user", RUN1, "user"), id="reviewed"),
    pytest.param(_rows(reviewed1="yes", reviewed2="changed"),
                 ("user", RUN1, "user"), id="yes-before-changed"),
    pytest.param(_rows(use1="no", use2="yes", reviewed1="changed"),
                 ("changed", RUN2, "user"), id="changed"),
    pytest.param(_rows(use1="no", use2="yes"), ("user", RUN2, "user"),
                 id="moved-use"),
    pytest.param(_rows(use1="no", use2="yes", reviewed1="bulk"),
                 ("user", RUN2, "user"), id="moved-use-before-bulk"),
    pytest.param(_rows(reviewed1="bulk"), ("bulk", RUN1, "bulk"), id="bulk"),
])
def test_decision(rows, expected):
    kind, path, decided_by = expected
    assert decide(rows, _review()) == Decision(kind, path, decided_by, None)


@pytest.mark.parametrize("rows, status, words", [
    pytest.param(_rows(use2="x"), {}, ["'x'", "use", "yes or no"], id="bad-use"),
    pytest.param(_rows(reviewed2="done"), {}, ["'done'", "reviewed", "yes or no"],
                 id="bad-reviewed"),
    pytest.param(_rows(use2="yes"), {}, [RUN1, RUN2, "one row"], id="two-marks"),
    pytest.param(_rows(reviewed2="yes"), {},
                 [f"use is yes for {RUN1!r}", f"reviewed is yes only on {RUN2!r}",
                  f"Move the yes in the use column to {RUN2!r}",
                  f"set reviewed to yes on the row of {RUN1!r}"],
                 id="yes-on-another-row-than-the-default"),
    pytest.param(_rows(use1="no", use2="yes", reviewed1="yes"), {},
                 [f"use is yes for {RUN2!r}", f"reviewed is yes only on {RUN1!r}"],
                 id="yes-on-another-row-than-the-moved-mark"),
    pytest.param(_rows(reviewed1="changed", reviewed2="yes"), {},
                 [f"reviewed is yes only on {RUN2!r}"], id="yes-beside-changed"),
    pytest.param(_rows(use1="no") + [_row("n/a", use="yes")], {},
                 ["'n/a'", "not an image of this session"], id="unknown-file"),
    pytest.param(_rows(), {"run1": "too_coarse"},
                 [RUN1, "raise --max-voxel-size"], id="too-coarse"),
    pytest.param(_rows(), {"run1": "unreadable"}, [RUN1, "damaged"], id="damaged"),
])
def test_invalid_rows(rows, status, words):
    decision = decide(rows, _review(**status))
    assert (decision.kind, decision.path) == ("invalid", None)
    for word in ["sub-01 ses-1", *words]:
        assert word in decision.problem


def test_image_that_is_not_downloaded_can_be_chosen():
    decision = decide(_rows(use1="no", use2="yes"), _review(run2="not_downloaded"))
    assert (decision.kind, decision.path) == ("user", RUN2)


def test_leading_dot_slash_is_accepted():
    rows = [_row("./" + RUN1, "yes", "yes")]
    assert decide(rows, _review()).path == RUN1


def test_session_without_a_session_folder():
    name = "sub-01/anat/sub-01_run-2_T1w.nii.gz"
    decision = decide([_row(name, use="yes")], _review(session=None))
    assert (decision.kind, decision.path) == ("user", name)


@pytest.mark.parametrize("filename", [
    "../../other.nii.gz",
    "sub-02/ses-1/anat/sub-02_ses-1_run-1_T1w.nii.gz",
    f"sub-02/../{RUN1}",
    f"/data/bids/{RUN1}",
])
def test_path_outside_the_session_is_refused(tmp_path, filename):
    path = _write(tmp_path, [_line(filename=filename, use="yes")])
    with pytest.raises(ChoicesError, match="line 2: filename"):
        read_choices(path)


ZEROS = "sub-0051456/anat/sub-0051456_run-1_T1w.nii.gz"
PADDED = "sub-01/ses-01/anat/sub-01_ses-01_run-1_T1w.nii.gz"


@pytest.mark.parametrize("participant, session, filename", [
    pytest.param("51456", "n/a", ZEROS, id="leading-zeros-dropped"),
    pytest.param("sub-01", "", PADDED, id="session-blank"),
    pytest.param("sub-01", "n/a", PADDED, id="session-n/a"),
    pytest.param("sub-01", "1", PADDED, id="session-zero-dropped"),
    pytest.param("sub-02", "n/a", "sub-03/anat/sub-03_T1w.nii.gz",
                 id="other-subject"),
])
def test_row_whose_ids_do_not_fit_its_file(tmp_path, participant, session, filename):
    path = _write(tmp_path, [
        _line(participant, session, filename, use="no", reviewed="yes")])
    with pytest.raises(ChoicesError) as error:
        read_choices(path)
    for words in ("line 2:", repr(filename), f"participant_id {participant!r}",
                  f"session_id {session!r}", "leading zeros", "sub- and ses-"):
        assert words in str(error.value)


def test_every_row_whose_ids_do_not_fit_is_named(tmp_path):
    path = _write(tmp_path, [_line("1"), _line(), _line("2")])
    with pytest.raises(ChoicesError) as error:
        read_choices(path)
    assert "line 2:" in str(error.value) and "line 4:" in str(error.value)
    assert "line 3:" not in str(error.value)


@pytest.mark.parametrize("filename", ["", "n/a"])
def test_row_without_a_file_may_name_any_session(tmp_path, filename):
    path = _write(tmp_path, [_line("51456", "n/a", filename, use="no")])
    assert list(read_choices(path)) == [("51456", None)]


HEADER = "\t".join(COLUMNS)


def _line(participant="sub-01", session="ses-1", filename=RUN1, default="yes",
          use="yes", reviewed="no"):
    return "\t".join((participant, session, filename, "1 x 1 x 1",
                      "several_runs", default, use, reviewed))


def _write(tmp_path, lines, header=HEADER, name="input_choices.tsv"):
    path = tmp_path / name
    path.write_bytes(("\n".join([header, *lines]) + "\n").encode("utf-8"))
    return path


def test_reads_rows_by_session_in_file_order(tmp_path):
    path = _write(tmp_path, [
        _line(filename=RUN2, use="no"),
        _line("02", "n/a", "sub-02/anat/a"),
        "",
        "\t" * 7,
        _line("01", "1"),
        _line("sub-03", "", "sub-03/anat/b", default="", use="", reviewed=""),
    ])
    table = read_choices(path)
    assert list(table) == [("01", "1"), ("02", None), ("03", None)]
    assert [r["filename"] for r in table[("01", "1")]] == [RUN2, RUN1]
    assert table[("01", "1")][1] == {
        "participant_id": "sub-01", "session_id": "ses-1", "filename": RUN1,
        "voxel_size_mm": "1 x 1 x 1", "flag": "several_runs",
        "default": "yes", "use": "yes", "reviewed": "no"}
    assert table[("02", None)][0]["participant_id"] == "sub-02"
    assert table[("02", None)][0]["session_id"] == "n/a"
    # Blank cells stay blank: they mark a row added by hand.
    added = table[("03", None)][0]
    assert added["session_id"] == "n/a"
    assert (added["default"], added["use"], added["reviewed"]) == ("", "", "")


def test_reads_a_table_saved_by_excel(tmp_path):
    plain = read_choices(_write(tmp_path, [_line(), _line(filename=RUN2, use="no")]))
    excel = tmp_path / "excel.tsv"
    lines = [
        HEADER,
        _line("sub-01 ", default="YES", use="Yes ", reviewed="No"),
        _line(filename=f'"{RUN2}"', use='"NO"'),
        "\t" * 7,
    ]
    for ending in ("\r\n", "\r"):
        excel.write_bytes(ending.join(lines).encode("utf-8-sig"))
        assert read_choices(excel) == plain


def test_columns_in_any_order_and_extra_columns(tmp_path):
    header = "\t".join(["note", *reversed(COLUMNS)])
    line = "\t".join(["looks fine", *reversed(_line().split("\t"))])
    plain = read_choices(_write(tmp_path, [_line()]))
    assert read_choices(_write(tmp_path, [line], header, "other.tsv")) == plain


def test_header_without_rows_is_empty(tmp_path):
    assert read_choices(_write(tmp_path, [])) == {}


@pytest.mark.parametrize("separator", [",", ";"])
def test_comma_separated_file_is_refused_with_advice(tmp_path, separator):
    path = _write(tmp_path, [_line().replace("\t", separator)],
                  HEADER.replace("\t", separator))
    with pytest.raises(ChoicesError, match="save it as tab-separated text"):
        read_choices(path)


def test_short_row_names_its_line(tmp_path):
    path = _write(tmp_path, [_line(), "sub-01\tses-1"])
    with pytest.raises(ChoicesError, match="line 3"):
        read_choices(path)


@pytest.mark.parametrize("content, message", [
    (b"", "empty"),
    (b"\n\n", "empty"),
    ((HEADER + "\n").encode("utf-16"), "UTF-8"),
    (HEADER.replace("\treviewed", "").encode(), "line 1.*reviewed"),
    ((HEADER + "\tuse\n").encode(), "line 1.*use"),
    (b"participant_id\n", "line 1.*tab"),
    (f"{HEADER}\n{_line()}\textra\n".encode(), "line 2"),
    (f"{HEADER}\n{_line(participant='')}\n".encode(), "line 2.*participant_id"),
    (f"{HEADER}\n{_line(participant='sub-')}\n".encode(), "line 2.*participant_id"),
    (f"{HEADER}\n{_line(participant='sub-0_1')}\n".encode(), "line 2.*participant_id"),
    (f"{HEADER}\n{_line(session='ses-../x')}\n".encode(), "line 2.*session_id"),
    (f'{HEADER}\n{_line(filename=chr(34) + RUN1)}\n'.encode(), "line 2"),
])
def test_unusable_file(tmp_path, content, message):
    path = tmp_path / "input_choices.tsv"
    path.write_bytes(content)
    with pytest.raises(ChoicesError, match=message):
        read_choices(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_choices(tmp_path / "none.tsv")


def test_two_quote_marks_do_not_hide_the_rows_between_them(tmp_path):
    notes = ["", '"', "", '"', ""]
    lines = [_line(f"sub-0{n}") + f"\t{note}" for n, note in enumerate(notes, 1)]
    path = _write(tmp_path, lines, HEADER + "\tnote")
    with pytest.raises(ChoicesError, match="^line 3: .*quote mark"):
        read_choices(path)


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
def test_unclosed_quote_names_the_line_it_is_on(tmp_path, ending):
    lines = [HEADER, _line(), _line(filename='"' + RUN2), _line("sub-02"),
             _line("sub-03")]
    path = tmp_path / "input_choices.tsv"
    path.write_bytes((ending.join(lines) + ending).encode())
    with pytest.raises(ChoicesError, match="^line 3: .*quote mark"):
        read_choices(path)


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
def test_line_numbers_with_quoted_cells_and_blank_lines(tmp_path, ending):
    lines = [HEADER, _line(filename=f'"{RUN1}"'), "", _line("sub-02", filename="n/a")]
    path = tmp_path / "input_choices.tsv"
    path.write_bytes(ending.join(lines).encode())
    table = read_choices(path)
    assert list(table) == [("01", "1"), ("02", "1")]
    assert table[("01", "1")][0]["filename"] == RUN1

    path.write_bytes(ending.join([*lines, "sub-03\tses-1"]).encode())
    with pytest.raises(ChoicesError, match="^line 5: "):
        read_choices(path)


# Writing the table again

KEY = ("01", "1")


def _name(run, session="1"):
    return (f"sub-01/ses-{session}/anat/"
            f"sub-01_ses-{session}_run-{run}_T1w.nii.gz")


def _now(runs=(1, 2), default=1, flags=("several_runs",), session="1",
         subject="01", voxel=(0.8, 0.8, 0.8), **status):
    """The review of a session as it is on disk now."""
    folder = Path(f"/data/bids/sub-{subject}/ses-{session}/anat")
    paths = {n: folder / f"sub-{subject}_ses-{session}_run-{n}_T1w.nii.gz"
             for n in runs}
    candidates = tuple(
        Candidate(path, status.get(f"run{n}", "ok"),
                  None if status.get(f"run{n}") in ("unreadable", "not_downloaded")
                  else voxel)
        for n, path in paths.items())
    return SessionReview(subject, session, candidates, paths.get(default), (),
                         flags)


def _old(marked=1, reviewed="no", default=1, runs=(1, 2)):
    """Rows as the check wrote them, then with the user's mark and word."""
    return {KEY: [_row(_name(n), "yes" if n == default else "no",
                       "yes" if n == marked else "no", reviewed)
                  for n in runs]}


def _hand(run, use="yes", reviewed="", default=""):
    row = _row(_name(run), default, use, reviewed)
    row.update(voxel_size_mm="", flag="")
    return row


def _cells(rows, *columns):
    return [tuple(row[c] for c in columns) for row in rows]


def _summary(rows):
    """(run or file name, default, use, reviewed) of each row."""
    def short(name):
        return int(name.split("_run-")[1].split("_")[0]) if "_run-" in name else name
    return [(short(r["filename"]), r["default"], r["use"], r["reviewed"])
            for r in rows]


def test_new_rows_for_a_session_that_needs_a_decision():
    table, messages = merge_choices([_now(flags=("several_runs", "contrast"))], {})
    assert messages == []
    assert table == {KEY: [
        {"participant_id": "sub-01", "session_id": "ses-1", "filename": _name(n),
         "voxel_size_mm": "0.8 x 0.8 x 0.8", "flag": "several_runs,contrast",
         "default": default, "use": default, "reviewed": "no"}
        for n, default in ((1, "yes"), (2, "no"))]}


def test_session_without_a_session_folder_or_flags_in_the_cells():
    review = SessionReview("01", None, (), None, (), ("no_usable_image",))
    table, _ = merge_choices([review], {})
    assert table == {("01", None): [
        {"participant_id": "sub-01", "session_id": "n/a", "filename": "n/a",
         "voxel_size_mm": "n/a", "flag": "no_usable_image", "default": "no",
         "use": "no", "reviewed": "no"}]}


def test_unknown_voxel_size_and_no_flags():
    review = _now(flags=(), run2="not_downloaded", voxel=(1.0, 1.0, 1.2000000476837158))
    table, _ = merge_choices([review], {KEY: [_hand(1)]})
    assert _cells(table[KEY][1:], "voxel_size_mm", "flag") == [("n/a", "n/a")]
    table, _ = merge_choices([_now(voxel=(1.0, 1.0, 1.2000000476837158))], {})
    assert table[KEY][0]["voxel_size_mm"] == "1 x 1 x 1.2"


def test_no_rows_and_nothing_blocking_gives_no_rows():
    assert merge_choices([_now(flags=("only_acq",))], {}) == ({}, [])


def test_damaged_default_is_not_marked():
    review = _now(flags=("unreadable",), run1="unreadable", run2="unreadable")
    table, _ = merge_choices([review], {})
    assert _summary(table[KEY]) == [(1, "yes", "no", "no"), (2, "no", "no", "no")]
    assert decide(table[KEY], review).kind == "open"
    again, _ = merge_choices([review], table, accept_default=True)
    assert again == table


def test_damaged_rows_are_refreshed_as_untouched():
    review = _now(runs=(1, 2, 3), flags=("unreadable",), run1="unreadable",
                  run2="unreadable", run3="unreadable")
    before, _ = merge_choices(
        [_now(flags=("unreadable",), run1="unreadable", run2="unreadable")], {})
    table, messages = merge_choices([review], before)
    assert messages == []
    assert _summary(table[KEY]) == [
        (1, "yes", "no", "no"), (2, "no", "no", "no"), (3, "no", "no", "no")]


def test_subjects_outside_the_limit_are_unchanged():
    other = {**_row("gone", "yes", "yes"), "participant_id": "sub-02"}
    tenth = {**other, "participant_id": "sub-10"}
    old = {("10", "1"): [tenth], ("02", "1"): [other]}
    table, messages = merge_choices([_now()], old, subject="01",
                                    accept_default=True)
    assert messages == []
    assert list(table) == [KEY, ("02", "1"), ("10", "1")]
    assert table[("02", "1")] == [other]
    assert table[("10", "1")] == [tenth]


@pytest.mark.parametrize("subject", [None, "01"])
def test_untouched_rows_of_a_session_that_is_gone_are_removed(subject):
    table, messages = merge_choices([], _old(), subject=subject)
    assert table == {}
    assert len(messages) == 1
    assert "sub-01 ses-1" in messages[0] and "removed" in messages[0]


def _damaged_default_rows():
    rows = _old(marked=None)
    for row in rows[KEY]:
        row["flag"] = "several_runs,unreadable"
    return rows


def test_rows_only_accepted_in_bulk_are_removed_with_their_session():
    table, messages = merge_choices([], _old(reviewed="bulk"))
    assert table == {}
    assert len(messages) == 1
    assert "sub-01 ses-1" in messages[0] and "removed" in messages[0]


def test_untouched_damaged_rows_of_a_session_that_is_gone_are_removed():
    assert merge_choices([], _damaged_default_rows())[0] == {}


@pytest.mark.parametrize("old", [
    pytest.param(_old(reviewed="yes"), id="reviewed"),
    pytest.param(_old(marked=2, reviewed="bulk"), id="bulk-then-moved-use"),
    pytest.param(_old(marked=None, reviewed="bulk"), id="bulk-then-unmarked"),
    pytest.param({KEY: [_row(_name(1), "yes", "yes", "yes"),
                        _row(_name(2), "no", "no", "bulk")]},
                 id="bulk-then-confirmed"),
    pytest.param(_old(reviewed="changed"), id="changed"),
    pytest.param(_old(marked=2), id="moved-use"),
    pytest.param(_old(marked=None), id="unmarked"),
    pytest.param({KEY: [_hand(2)]}, id="added-by-hand"),
    pytest.param({KEY: [_hand(1, use="no", reviewed="yes")]}, id="left-out-by-hand"),
])
def test_decided_rows_of_a_session_that_is_gone_are_kept(old):
    assert merge_choices([], old, accept_default=True) == (old, [])


def _merge_twice(review, old):
    """The merged table, after checking that a second merge changes nothing."""
    table, messages = merge_choices([review], old)
    assert messages == []
    assert merge_choices([review], table, accept_default=True) == (table, [])
    return table


@pytest.mark.parametrize("flags", [("several_runs",), ()])
def test_rows_added_by_hand_are_kept_and_the_others_filled_in(flags):
    table = _merge_twice(_now(flags=flags), {KEY: [_hand(2)]})
    assert _summary(table[KEY]) == [(1, "yes", "no", "yes"), (2, "no", "yes", "yes")]
    assert _cells(table[KEY][1:], "voxel_size_mm", "flag") == [
        ("0.8 x 0.8 x 0.8", ",".join(flags) or "n/a")]
    assert decide(table[KEY], _now()).path == RUN2


def test_hand_added_mark_on_the_default_stays_the_users_choice():
    review = _now(flags=())
    old = {KEY: [_hand(1)]}
    assert decide(old[KEY], review).kind == "user"
    table = _merge_twice(review, old)
    assert _summary(table[KEY]) == [(1, "yes", "yes", "yes"), (2, "no", "no", "yes")]
    assert decide(table[KEY], review).kind == "user"


def test_new_scan_after_a_hand_added_row_left_the_session_out():
    one = _now(runs=(1,), flags=())
    table = _merge_twice(one, {KEY: [_hand(1, use="no", reviewed="yes")]})
    assert _summary(table[KEY]) == [(1, "yes", "no", "yes")]
    assert decide(table[KEY], one).kind == "left_out"

    table, messages = merge_choices([_now()], table)
    assert _summary(table[KEY]) == [
        (1, "yes", "no", "changed"), (2, "no", "no", "changed")]
    assert len(messages) == 1 and "leave the session out" in messages[0]
    assert decide(table[KEY], _now()).kind == "open"


@pytest.mark.parametrize("row", [
    pytest.param(_hand(1, use="x"), id="wrong-word"),
    pytest.param(_hand(2, reviewed="done"), id="wrong-reviewed"),
])
def test_invalid_hand_added_row_stays_as_typed(row):
    table = _merge_twice(_now(), {KEY: [row]})
    assert row in table[KEY]
    assert decide(table[KEY], _now()).kind == "invalid"


def test_untouched_rows_are_removed_when_nothing_blocks():
    assert merge_choices([_now(flags=())], _old()) == ({}, [])


@pytest.mark.parametrize("old", [
    pytest.param(_old(), id="same"),
    pytest.param(_old(reviewed=""), id="blank-reviewed"),
    pytest.param(_old(runs=(1,)), id="new-image"),
    pytest.param(_old(default=2, marked=2), id="other-default"),
])
def test_untouched_rows_are_written_fresh(old):
    fresh, _ = merge_choices([_now()], {})
    assert merge_choices([_now()], old) == (fresh, [])


@pytest.mark.parametrize("reviewed", ["yes", "bulk", "changed"])
def test_chosen_image_that_is_gone_leaves_no_mark(reviewed):
    old = _old(marked=2, reviewed=reviewed, runs=(1, 2, 3))
    table, messages = merge_choices([_now(runs=(1, 3))], old)
    assert _summary(table[KEY]) == [
        (1, "yes", "no", "changed"), (3, "no", "no", "changed")]
    assert len(messages) == 1
    assert "sub-01 ses-1" in messages[0] and RUN2 in messages[0]
    assert "leave the session out" in messages[0]


@pytest.mark.parametrize("old, earlier", [
    pytest.param(_old(marked=2), RUN2, id="moved-use"),
    pytest.param(_old(reviewed="yes"), RUN1, id="reviewed"),
    pytest.param(_old(reviewed="bulk"), RUN1, id="bulk"),
])
def test_new_image_asks_to_confirm_the_choice(old, earlier):
    table, messages = merge_choices([_now(runs=(1, 2, 3), flags=())], old)
    marks = [(r["use"], r["reviewed"]) for r in table[KEY]]
    assert marks == [("yes" if r == earlier else "no", "changed")
                     for r in (_name(1), _name(2), _name(3))]
    assert len(messages) == 1
    assert earlier in messages[0] and "reviewed to yes" in messages[0]


def test_new_image_after_leaving_a_session_out():
    table, messages = merge_choices(
        [_now(runs=(1, 2, 3))], _old(marked=None, reviewed="yes"))
    assert _cells(table[KEY], "use", "reviewed") == [("no", "changed")] * 3
    assert "leave the session out" in messages[0]
    assert decide(table[KEY], _now(runs=(1, 2, 3))).kind == "open"


def test_changed_session_is_not_announced_twice():
    table, _ = merge_choices([_now(runs=(1, 2, 3))], _old(reviewed="yes"))
    assert merge_choices([_now(runs=(1, 2, 3))], table,
                         accept_default=True) == (table, [])


def test_bulk_and_another_default():
    table, messages = merge_choices([_now(default=2)], _old(reviewed="bulk"))
    assert _summary(table[KEY]) == [
        (1, "no", "yes", "changed"), (2, "yes", "no", "changed")]
    assert len(messages) == 1 and RUN1 in messages[0]


def test_same_files_keep_edits_and_refresh_the_other_cells():
    old = _old(marked=2, reviewed="yes")
    old[KEY][1]["filename"] = "./" + RUN2
    table, messages = merge_choices(
        [_now(default=2, flags=("contrast",), voxel=(1, 1, 1))], old)
    assert messages == []
    assert _summary(table[KEY]) == [(1, "no", "no", "yes"), (2, "yes", "yes", "yes")]
    assert table[KEY][1]["filename"] == "./" + RUN2
    assert _cells(table[KEY], "voxel_size_mm", "flag") == [("1 x 1 x 1", "contrast")] * 2
    assert old[KEY][0]["flag"] == "several_runs"  # the input is not changed


def test_default_moving_onto_the_choice_keeps_it_a_choice():
    table = _merge_twice(_now(), _old(marked=2))
    assert _summary(table[KEY]) == [(1, "yes", "no", "yes"), (2, "no", "yes", "yes")]
    moved = _now(default=2)
    table = _merge_twice(moved, table)
    table = _merge_twice(moved, table)
    assert _summary(table[KEY]) == [(1, "no", "no", "yes"), (2, "yes", "yes", "yes")]
    assert decide(table[KEY], moved).kind == "user"
    later = _merge_twice(_now(default=2, flags=()), table)
    assert decide(later[KEY], moved).kind == "user"


@pytest.mark.parametrize("old", [
    pytest.param(_old(marked=None), id="no-mark"),
    pytest.param({KEY: _rows(use2="yes")}, id="two-marks"),
    pytest.param({KEY: _rows(use2="x")}, id="wrong-word"),
    pytest.param({KEY: _rows(reviewed2="done")}, id="wrong-reviewed"),
    pytest.param({KEY: _rows(use1="no") + [_hand(9)]}, id="unknown-file"),
    pytest.param({KEY: _rows() + [_row(RUN2, "no", "yes")]}, id="row-twice"),
])
def test_unfinished_edits_and_mistakes_stay_as_typed(old):
    for review in (_now(), _now(flags=())):
        table, messages = merge_choices([review], old, accept_default=True)
        assert messages == []
        typed = [(r["filename"], r["use"], r["reviewed"]) for r in old[KEY]]
        assert _cells(table[KEY], "filename", "use", "reviewed") == typed


def test_mark_on_a_too_coarse_image_stays():
    review = _now(run2="too_coarse")
    table, _ = merge_choices([review], _old(marked=2))
    assert _cells(table[KEY], "use") == [("no",), ("yes",)]
    assert decide(table[KEY], review).kind == "invalid"


def test_unfinished_edit_survives_a_time_without_a_usable_image():
    coarse = _now(default=None, flags=("no_usable_image",), run1="too_coarse",
                  run2="too_coarse")
    table, messages = merge_choices([coarse], _old(marked=None))
    assert _cells(table[KEY], "default", "reviewed") == [("no", "changed")] * 2
    assert len(messages) == 1 and "default image changed" in messages[0]
    table = _merge_twice(_now(), table)
    assert _summary(table[KEY]) == [
        (1, "yes", "no", "changed"), (2, "no", "no", "changed")]


def test_removing_the_default_row_is_not_undone_silently():
    old = {KEY: [_row(RUN2)]}
    table, messages = merge_choices([_now()], old)
    assert _cells(table[KEY], "use", "reviewed") == [("no", "changed")] * 2
    assert len(messages) == 1


def test_accept_default_marks_untouched_sessions():
    table, messages = merge_choices([_now()], {}, accept_default=True)
    assert messages == []
    assert _cells(table[KEY], "use", "reviewed") == [("yes", "bulk"), ("no", "bulk")]
    assert merge_choices([_now()], _old(), accept_default=True) == (table, [])
    assert merge_choices([_now()], table) == (table, [])


@pytest.mark.parametrize("old", [
    pytest.param(_old(reviewed="yes"), id="reviewed"),
    pytest.param(_old(reviewed="changed"), id="changed"),
    pytest.param(_old(marked=2), id="moved-use"),
    pytest.param(_old(marked=None), id="half-finished"),
])
def test_accept_default_leaves_touched_sessions(old):
    table, _ = merge_choices([_now()], old, accept_default=True)
    assert _cells(table[KEY], "use") == _cells(old[KEY], "use")
    assert "bulk" not in {row["reviewed"] for row in table[KEY]}


def test_rerun_without_changes_gives_the_same_table(tmp_path):
    reviews = [_now(), _now(subject="02", runs=(), default=None,
                            flags=("no_usable_image",))]
    first, _ = merge_choices(reviews, {})
    write_choices(tmp_path / "t.tsv", first)
    second, messages = merge_choices(reviews, read_choices(tmp_path / "t.tsv"))
    assert (second, messages) == (first, [])
    assert list(second) == [KEY, ("02", "1")]


def test_written_table_reads_back_equal(tmp_path):
    table, _ = merge_choices([_now()], {KEY: [_hand(2), _hand(1, use="")]})
    table[KEY] += [dict(_row(f"sub-01/ses-1/anat/{number}"), flag=text)
                   for number, text in enumerate(
                       ('a "quoted" text', '"starts with a quote', "a\ttab", "Zoë"))]
    path = tmp_path / "new folder" / "input_choices.tsv"
    assert write_choices(path, table) is None
    assert read_choices(path) == table
    data = path.read_bytes()
    assert data.startswith(HEADER.encode() + b"\n") and b"\r" not in data
    assert os.listdir(path.parent) == ["input_choices.tsv"]


@pytest.mark.parametrize("cell", ["two\nlines", "two\rlines"])
def test_cell_with_a_line_break_is_not_written(tmp_path, cell):
    path = _write(tmp_path, [_line()])
    before = path.read_bytes()
    with pytest.raises(ChoicesError, match="sub-01 ses-1.*line break"):
        write_choices(path, {KEY: [_row(cell)]})
    assert path.read_bytes() == before
    assert os.listdir(tmp_path) == ["input_choices.tsv"]


def test_two_backups_in_one_second_are_both_kept(tmp_path, monkeypatch):
    class Clock(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 2, 3, 4, 5)

    monkeypatch.setattr("src.antspy.input_choices.datetime", Clock)
    path = tmp_path / "input_choices.tsv"
    contents, backups = [], []
    for run in (1, 2, 3, 4):
        backups.append(write_choices(path, {KEY: [_row(_name(run))]}))
        contents.append(path.read_bytes())
    stem = "input_choices_20260102-030405"
    assert [b and b.name for b in backups] == [
        None, f"{stem}.tsv", f"{stem}-2.tsv", f"{stem}-3.tsv"]
    assert [b.read_bytes() for b in backups[1:]] == contents[:3]


def test_failed_write_leaves_the_old_table(tmp_path, monkeypatch):
    path = _write(tmp_path, [_line()])
    before = path.read_bytes()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        write_choices(path, {KEY: [_row(RUN2)]})
    assert path.read_bytes() == before
    assert not [p for p in os.listdir(tmp_path)
                if p.endswith(".tmp") or p.startswith(".")]


def test_rewriting_keeps_the_file_permissions(tmp_path):
    path = _write(tmp_path, [_line()])
    path.chmod(0o664)
    write_choices(path, {KEY: [_row(RUN2)]})
    assert path.stat().st_mode & 0o777 == 0o664


def test_typo_while_the_default_moves_onto_the_choice():
    table = _old(marked=2)
    table[KEY][0]["reviewed"] = "yse"
    table = _merge_twice(_now(default=2), table)
    assert _cells(table[KEY], "default", "use", "reviewed") == [
        ("yes", "no", "yse"), ("no", "yes", "no")]

    table[KEY][0]["reviewed"] = "no"  # the user fixes the typo
    assert decide(table[KEY], _now(default=2)).kind == "user"
    table = _merge_twice(_now(), table)
    assert _cells(table[KEY], "use") == [("no",), ("yes",)]
    assert decide(table[KEY], _now()).kind == "user"


MARKED = ("To confirm the marked image, set reviewed to yes on its row. To use "
          "another image, move the yes in the use column to it and set reviewed "
          "to yes on that row.")
UNMARKED = ("To use an image, write yes in its use column and set reviewed to "
            "yes on that row. To leave the session out, only set reviewed to yes "
            "on the session's rows.")


def _changed(old, text):
    """The rows and review after a new image, with the advice checked."""
    review = _now(runs=(1, 2, 3))
    table, messages = merge_choices([review], old)
    assert len(messages) == 1 and messages[0].endswith(text)
    assert decide(table[KEY], review).kind in ("changed", "open")
    return table[KEY], review


@pytest.mark.parametrize("move_to", [None, 3])
def test_following_the_advice_for_a_marked_image(move_to):
    rows, review = _changed(_old(marked=2), MARKED)
    if move_to:
        rows[1]["use"], rows[move_to - 1]["use"] = "no", "yes"
    rows[(move_to or 2) - 1]["reviewed"] = "yes"
    decision = decide(rows, review)
    assert (decision.kind, decision.path) == ("user", _name(move_to or 2))


def test_following_the_advice_again_after_confirming():
    """Confirm a changed session, then use another image twice, each time as
    the advice says, with no check in between."""
    rows, review = _changed(_old(marked=2), MARKED)
    rows[1]["reviewed"] = "yes"
    for run in (1, 3):
        for row in rows:
            row["use"] = "no"
        rows[run - 1].update(use="yes", reviewed="yes")
        decision = decide(rows, review)
        assert (decision.kind, decision.path) == ("user", _name(run))


@pytest.mark.parametrize("use", [None, 3])
def test_following_the_advice_when_no_image_is_marked(use):
    rows, review = _changed(_old(marked=None, reviewed="yes"), UNMARKED)
    if use:
        rows[use - 1]["use"] = "yes"
    for row in [rows[use - 1]] if use else rows:
        row["reviewed"] = "yes"
    decision = decide(rows, review)
    assert (decision.kind, decision.path) == (
        ("user", _name(use)) if use else ("left_out", None))


def test_second_change_before_the_first_was_confirmed():
    table, _ = merge_choices(
        [_now(runs=(1, 3))], _old(marked=2, reviewed="yes", runs=(1, 2, 3)))
    _, messages = merge_choices([_now(runs=(1, 3, 4))], table)
    assert "An earlier change was not confirmed yet." in messages[0]
    assert "No image was chosen" not in messages[0]
