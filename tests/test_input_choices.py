"""The table where users say which image to use."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.antspy.input_choices import (  # noqa: E402
    COLUMNS, ChoicesError, Decision, decide, read_choices)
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
    pytest.param(_rows(reviewed2="yes"), ("user", RUN1, "user"), id="reviewed"),
    pytest.param(_rows(reviewed1="changed", reviewed2="yes"),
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
def test_path_outside_the_session_is_invalid(tmp_path, filename):
    path = _write(tmp_path, [_line(filename=filename, use="yes")])
    rows = read_choices(path)[("01", "1")]
    assert decide(rows, _review()).kind == "invalid"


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
        _line("02", "n/a", "a"),
        "",
        "\t" * 7,
        _line("01", "1"),
        _line("sub-03", "", "b", default="", use="", reviewed=""),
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
    lines = [HEADER, _line(filename=f'"{RUN1}"'), "", _line("sub-02")]
    path = tmp_path / "input_choices.tsv"
    path.write_bytes(ending.join(lines).encode())
    table = read_choices(path)
    assert list(table) == [("01", "1"), ("02", "1")]
    assert table[("01", "1")][0]["filename"] == RUN1

    path.write_bytes(ending.join([*lines, "sub-03\tses-1"]).encode())
    with pytest.raises(ChoicesError, match="^line 5: "):
        read_choices(path)
