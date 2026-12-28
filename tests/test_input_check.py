"""The --check-inputs command: find unclear sessions before any job."""
import os
import stat
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# src.run is imported inside the tests. Imported here, at collection, it would
# bind the real pybids before tests/test_run.py installs its mocks.

HEADER = "participant_id\tsession_id\tfilename\tvoxel_size_mm\tflag\tdefault\tuse\treviewed"


def _image(bids, subject, name="", session=None, voxel=2.0):
    """A 100 mm cube. ``name`` is what follows the subject and session labels."""
    import nibabel as nib
    import numpy as np
    folder = bids / f"sub-{subject}"
    prefix = f"sub-{subject}"
    if session:
        folder /= f"ses-{session}"
        prefix += f"_ses-{session}"
    name = f"_{name}" if name else ""
    path = folder / "anat" / f"{prefix}{name}_T1w.nii.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    side = round(100 / voxel)
    nib.save(nib.Nifti1Image(np.zeros((side,) * 3, dtype=np.uint8),
                             np.diag([voxel, voxel, voxel, 1.0])), str(path))
    return path


def _two_runs(bids, subject="01", session=None):
    return [_image(bids, subject, f"run-{run}", session) for run in (1, 2)]


def _damaged(bids, subject, name):
    path = _image(bids, subject, name)
    path.write_bytes(b"not a nifti image" * 100)


def _missing(bids, subject, name):
    path = _image(bids, subject, name)
    path.unlink()
    path.symlink_to(path.with_name("no-such-object"))


@pytest.fixture(autouse=True)
def _no_segmenter_and_no_layout():
    """The check runs without a GPU and without reading the dataset with pybids."""
    from src import run  # noqa: F401
    with patch("src.run.ANTsSegmentation", side_effect=AssertionError("segmenter")), \
         patch("src.run.BIDSLayout", side_effect=AssertionError("layout")):
        yield


def _main(*argv):
    from src import run
    with patch.object(sys, "argv", ["ants-nidm", *map(str, argv)]):
        return run.main()


def _check(tmp_path, *options):
    return _main(tmp_path / "bids", tmp_path / "out", "participant", "--check-inputs",
                 *options)


def _out(tmp_path):
    return tmp_path / "out" / "input_check"


def _table(tmp_path):
    return _out(tmp_path) / "input_choices.tsv"


def _rows(tmp_path):
    lines = _table(tmp_path).read_text().splitlines()
    assert lines[0] == HEADER
    return [dict(zip(HEADER.split("\t"), line.split("\t"))) for line in lines[1:]]


def _summary(tmp_path):
    return (_out(tmp_path) / "summary.txt").read_text()


def _edit(tmp_path, subject, run, **cells):
    """Change cells of one run's row, as a user would."""
    lines = _table(tmp_path).read_text().splitlines()
    columns = HEADER.split("\t")
    changed = 0
    for number, line in enumerate(lines[1:], 1):
        row = dict(zip(columns, line.split("\t")))
        if row["participant_id"] == f"sub-{subject}" and f"_run-{run}_" in row["filename"]:
            row.update(cells)
            lines[number] = "\t".join(row[c] for c in columns)
            changed += 1
    assert changed == 1
    _table(tmp_path).write_text("\n".join(lines) + "\n")


def test_check_needs_no_gpu_and_no_segmenter(tmp_path, capsys):
    _two_runs(tmp_path / "bids")

    assert _check(tmp_path) == 3

    assert [(r["default"], r["use"], r["reviewed"]) for r in _rows(tmp_path)] == [
        ("yes", "yes", "no"), ("no", "no", "no")]
    assert (_out(tmp_path) / "index.html").is_file()
    assert list((_out(tmp_path) / "pictures").rglob("*.png"))
    assert _summary(tmp_path) in capsys.readouterr().out


def test_clean_dataset_exits_zero(tmp_path):
    _image(tmp_path / "bids", "01")

    assert _check(tmp_path) == 0

    # A job can still be given the table.
    assert _rows(tmp_path) == []
    assert (_out(tmp_path) / "index.html").is_file()
    assert "Sessions checked: 1\n" in _summary(tmp_path)
    assert "No session needs a decision." in _summary(tmp_path)


def test_reviewed_table_exits_zero_on_the_second_run(tmp_path):
    _two_runs(tmp_path / "bids")
    assert _check(tmp_path) == 3
    _edit(tmp_path, "01", 1, use="no")
    _edit(tmp_path, "01", 2, use="yes")

    assert _check(tmp_path) == 0

    assert [(r["use"], r["reviewed"]) for r in _rows(tmp_path)] == [
        ("no", "yes"), ("yes", "yes")]
    assert "you chose an image: 1" in _summary(tmp_path)
    assert list(_out(tmp_path).glob("input_choices_*.tsv"))


def test_accept_default_inputs_exits_zero_and_writes_bulk(tmp_path):
    _two_runs(tmp_path / "bids")

    assert _check(tmp_path, "--accept-default-inputs") == 0

    assert [r["reviewed"] for r in _rows(tmp_path)] == ["bulk", "bulk"]
    assert "default accepted for the whole dataset: 1" in _summary(tmp_path)


def test_accept_default_leaves_no_usable_image_open(tmp_path):
    _image(tmp_path / "bids", "01", voxel=4.0)
    _two_runs(tmp_path / "bids", "02")

    assert _check(tmp_path, "--accept-default-inputs") == 3

    assert [r["reviewed"] for r in _rows(tmp_path)] == ["no", "bulk", "bulk"]
    assert "A session with no usable image" in _summary(tmp_path)


def test_no_pictures(tmp_path):
    _two_runs(tmp_path / "bids")

    assert _check(tmp_path, "--no-pictures") == 3

    assert not (_out(tmp_path) / "pictures").exists()
    assert "skipped (--no-pictures)" in (_out(tmp_path) / "index.html").read_text()


def test_max_voxel_size_is_the_one_the_jobs_use(tmp_path):
    _image(tmp_path / "bids", "01", voxel=4.0)

    assert _check(tmp_path) == 3
    assert _check(tmp_path, "--max-voxel-size", "5") == 0


def _files(folder):
    """Every file and folder under ``folder`` with its content or time."""
    return {p.relative_to(folder).as_posix():
            p.read_bytes() if p.is_file() else None
            for p in folder.rglob("*")}


def test_invalid_edit_exits_one_and_keeps_the_table(tmp_path, caplog):
    _two_runs(tmp_path / "bids", "01")
    _two_runs(tmp_path / "bids", "02")
    assert _check(tmp_path) == 3
    _edit(tmp_path, "01", 2, use="yes")  # two images marked
    _edit(tmp_path, "02", 1, reviewed="maybe")
    before = _files(_out(tmp_path))

    with caplog.at_level("INFO"):
        assert _check(tmp_path) == 1

    assert _files(_out(tmp_path)) == before
    assert "sub-01: use is yes on 2 rows" in caplog.text
    assert "sub-02: the reviewed column says 'maybe'" in caplog.text
    assert "was left as it was" in caplog.text


def test_unreadable_table_exits_one_and_names_the_file(tmp_path, caplog):
    _two_runs(tmp_path / "bids")
    _table(tmp_path).parent.mkdir(parents=True)
    _table(tmp_path).write_text("participant_id,use\n")

    assert _check(tmp_path) == 1

    assert f"{_table(tmp_path)}: line 1: the columns are not separated by tabs" in caplog.text
    assert "was left as it was" in caplog.text
    assert _files(_out(tmp_path)) == {"input_choices.tsv": b"participant_id,use\n"}


def test_chosen_image_gone_exits_three_not_one(tmp_path, caplog):
    _, second = _two_runs(tmp_path / "bids")
    _image(tmp_path / "bids", "01", "run-3")
    assert _check(tmp_path) == 3
    _edit(tmp_path, "01", 1, use="no")
    _edit(tmp_path, "01", 2, use="yes")
    second.unlink()

    assert _check(tmp_path) == 3

    assert [(r["use"], r["reviewed"]) for r in _rows(tmp_path)] == [
        ("no", "changed"), ("no", "changed")]
    message = "sub-01: the list of images changed."
    assert message in _summary(tmp_path)
    assert message in caplog.text
    assert "changed since an earlier check: 1" in _summary(tmp_path)


def _rows_of(tmp_path, subject):
    return [r for r in _rows(tmp_path) if r["participant_id"] == f"sub-{subject}"]


def test_one_subject_still_reports_others_open(tmp_path):
    _two_runs(tmp_path / "bids", "01")
    _image(tmp_path / "bids", "02")
    assert _check(tmp_path) == 3
    before = _rows_of(tmp_path, "01")

    assert _check(tmp_path, "--participant-label", "02") == 3

    assert _rows_of(tmp_path, "01") == before and len(before) == 2
    assert "Only sub-02 was checked." in _summary(tmp_path)
    assert "other subjects still waiting for a decision: 1" in _summary(tmp_path)


@pytest.mark.parametrize("edits", [
    [(2, {"use": "yes"})],
    [(1, {"reviewed": "yes"}), (2, {"use": "yes"})],
    [(1, {"use": "maybe"})],
    [(1, {"reviewed": "maybe"})],
    [(1, {"reviewed": "yes"}), (2, {"reviewed": "maybe"})],
    [(2, {"reviewed": "yes"})],
], ids=["two_marks", "two_marks_reviewed", "bad_use", "bad_reviewed",
        "bad_reviewed_beside_yes", "yes_on_another_row"])
def test_one_subject_check_waits_for_mistakes_of_others(tmp_path, edits):
    _two_runs(tmp_path / "bids", "01")
    _image(tmp_path / "bids", "02")
    assert _check(tmp_path) == 3
    for run, cells in edits:
        _edit(tmp_path, "01", run, **cells)
    before = _rows_of(tmp_path, "01")

    assert _check(tmp_path, "--participant-label", "02") == 3

    assert _rows_of(tmp_path, "01") == before
    summary = _summary(tmp_path)
    assert "Sessions of other subjects with mistakes in their rows: 1\n" in summary
    assert "without --participant-label" in summary
    assert "still waiting for a decision" not in summary
    assert "No session needs a decision" not in summary
    assert _check(tmp_path) == 1


# One case or more for each rule of judge_cells.
@pytest.mark.parametrize("edits, status", [
    ([(1, {"reviewed": "yes"})], 0),
    ([(1, {"reviewed": "yes"}), (2, {"reviewed": "changed"})], 0),
    ([(1, {"use": "no", "reviewed": "yes"}), (2, {"reviewed": "changed"})], 0),
    ([(1, {"reviewed": "changed"})], 3),
    ([(1, {"use": "no"}), (2, {"use": "yes", "reviewed": "changed"})], 3),
    ([(1, {"use": "no"})], 3),
    ([(1, {"use": "no", "reviewed": "bulk"}), (2, {"reviewed": "bulk"})], 3),
    ([(1, {"use": "no"}), (2, {"use": "yes"})], 0),
    ([(1, {"reviewed": "bulk"}), (2, {"reviewed": "bulk"})], 0),
    ([], 3),
], ids=["reviewed", "reviewed_and_changed", "left_out_and_changed", "changed",
        "moved_but_changed", "unmarked", "unmarked_bulk", "moved", "bulk",
        "untouched"])
def test_one_subject_and_full_check_agree(tmp_path, edits, status):
    _two_runs(tmp_path / "bids", "01")
    _image(tmp_path / "bids", "02")
    assert _check(tmp_path) == 3
    for run, cells in edits:
        _edit(tmp_path, "01", run, **cells)

    # First the check of sub-02, which leaves the rows of sub-01 as they are.
    assert _check(tmp_path, "--participant-label", "sub-02") == status
    assert _check(tmp_path) == status


def test_unknown_subject_exits_one(tmp_path, caplog):
    _image(tmp_path / "bids", "01")

    assert _check(tmp_path, "--participant-label", "09") == 1

    assert "Subject sub-09 not found" in caplog.text
    assert not _out(tmp_path).exists()


@pytest.mark.parametrize("make", [False, True], ids=["no_folder", "no_subjects"])
def test_no_subjects_exits_one(tmp_path, caplog, make):
    if make:
        (tmp_path / "bids").mkdir()

    assert _check(tmp_path) == 1

    assert "No sub-* folder" in caplog.text
    assert not _out(tmp_path).exists()


@pytest.mark.parametrize("options, message", [
    (["--accept-default-inputs"], "--accept-default-inputs needs --check-inputs"),
    (["--no-pictures"], "--no-pictures needs --check-inputs"),
    (["--check-inputs", "--skip-ants", "--ants-input", "x", "--method", "fusion"],
     "--check-inputs cannot be used with --skip-ants"),
    (["--check-inputs", "--session-label", "1"],
     "--check-inputs cannot be used with --session-label"),
], ids=["accept", "pictures", "skip_ants", "session"])
def test_usage_errors(tmp_path, capsys, options, message):
    with pytest.raises(SystemExit) as error:
        _main(tmp_path / "bids", tmp_path / "out", "participant", *options)

    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_nothing_is_written_to_the_bids_folder(tmp_path):
    bids = tmp_path / "bids"
    _two_runs(bids)
    _image(bids, "02", voxel=4.0)

    def listing():
        return {str(p): (p.lstat().st_size, p.lstat().st_mtime_ns)
                for p in [bids, *bids.rglob("*")]}

    before = listing()
    folders = [p for p in [bids, *bids.rglob("*")] if p.is_dir()]
    modes = {p: stat.S_IMODE(p.stat().st_mode) for p in folders}
    try:
        for folder in folders:
            os.chmod(folder, 0o555)
        assert _check(tmp_path) == 3
    finally:
        for folder, mode in modes.items():
            os.chmod(folder, mode)

    assert listing() == before


def test_summary_counts_and_datalad_command(tmp_path):
    bids = tmp_path / "bids"
    _two_runs(bids, "01", session="1")
    _image(bids, "02", "run-1")
    _missing(bids, "02", "run-2")
    _damaged(bids, "02", "run-3")
    _image(bids, "03", "acq-mprage")
    (bids / "sub-04").mkdir()
    _missing(bids, "05", "")  # one image, nothing to decide
    _image(bids, "02b")

    assert _check(tmp_path) == 3

    summary = _summary(tmp_path)
    for line in (
            "Sessions checked: 5",
            "2 with several runs of the same scan (several_runs)",
            "1 with a damaged image (unreadable)",
            "Sessions whose only usable image has an acq- label (no decision needed): 1",
            "Other sessions with images not downloaded, so voxel size not checked: 1",
            "Sessions without an anat folder: 1 (sub-04)",
            "no choice yet: 2",
            "2 sessions still need a decision.",
            "set reviewed to yes",
            "then set reviewed to yes on the marked image's row",
            "setting reviewed to yes on its rows leaves it out",
            "move the yes in the use column to its row and set reviewed to yes on "
            "that row",
            "set use to no on all its rows",
            "input_choices.tsv",
            "index.html",
            "exit status 3"):
        assert line in summary
    commands = [line.strip() for line in summary.splitlines() if "datalad get" in line]
    assert commands == ["datalad get sub-02/anat/sub-02_run-2_T1w.nii.gz"]
    assert "contrast" not in summary


def test_acq_line_leaves_out_sessions_that_need_a_decision(tmp_path):
    _image(tmp_path / "bids", "01", "acq-mprage")
    _image(tmp_path / "bids", "02", "acq-mprage_ce-gad")

    assert _check(tmp_path) == 3

    assert ("Sessions whose only usable image has an acq- label (no decision "
            "needed): 1\n") in _summary(tmp_path)


def test_datalad_lists_only_images_that_are_needed(tmp_path):
    for subject in ("01", "02", "03"):
        _image(tmp_path / "bids", subject, "run-1")
        _missing(tmp_path / "bids", subject, "run-2")
    assert _check(tmp_path) == 3
    _edit(tmp_path, "01", 1, use="no", reviewed="yes")  # left out
    _edit(tmp_path, "02", 1, use="no")
    _edit(tmp_path, "02", 2, use="yes")  # the missing image
    _edit(tmp_path, "03", 1, reviewed="yes")  # the downloaded image

    assert _check(tmp_path) == 0

    commands = [line.strip() for line in _summary(tmp_path).splitlines()
                if "datalad get" in line]
    assert commands == ["datalad get sub-02/anat/sub-02_run-2_T1w.nii.gz"]


def test_a_later_failure_leaves_no_old_summary(tmp_path):
    _image(tmp_path / "bids", "01")
    assert _check(tmp_path) == 0
    assert (_out(tmp_path) / "summary.txt").is_file()
    _two_runs(tmp_path / "bids", "02")

    with patch("src.antspy.input_check.write_page", side_effect=OSError("disk full")):
        assert _check(tmp_path) == 1

    assert len(_rows(tmp_path)) == 2
    assert not (_out(tmp_path) / "summary.txt").exists()


def test_acq_line_leaves_out_a_changed_session(tmp_path):
    runs = [_image(tmp_path / "bids", "01", f"acq-mprage_run-{run}") for run in (1, 2)]
    assert _check(tmp_path) == 3
    for run in (1, 2):
        _edit(tmp_path, "01", run, reviewed="yes")
    runs[1].unlink()

    assert _check(tmp_path) == 3

    assert ("Sessions whose only usable image has an acq- label (no decision "
            "needed): 0\n") in _summary(tmp_path)


def test_summary_says_how_to_give_the_jobs_the_table(tmp_path):
    option = "--input-choices <path to input_choices.tsv>"
    _image(tmp_path / "bids", "01")
    assert _check(tmp_path) == 0
    assert option in _summary(tmp_path)

    _two_runs(tmp_path / "bids", "02")
    assert _check(tmp_path) == 3
    steps = _summary(tmp_path).split("What to do next")[1]
    assert "3. Run the check again.\n4. " in steps
    assert option in steps.split("\n4. ")[1]


def test_the_note_on_unusable_images_comes_before_running_again(tmp_path):
    _image(tmp_path / "bids", "01", voxel=4.0)

    assert _check(tmp_path) == 3

    steps = _summary(tmp_path).split("What to do next")[1]
    note = steps.index("A session with no usable image")
    assert steps.index("2. Edit") < note < steps.index("3. Run the check again.")


def _add_row(tmp_path, *cells):
    with open(_table(tmp_path), "a") as table:
        table.write("\t".join(cells) + "\n")


def test_row_with_a_dropped_zero_stops_the_check(tmp_path, caplog):
    _two_runs(tmp_path / "bids", "0051456")
    assert _check(tmp_path) == 3
    _add_row(tmp_path, "51456", "n/a",
             "sub-0051456/anat/sub-0051456_run-2_T1w.nii.gz", "", "", "", "no", "yes")
    before = _files(_out(tmp_path))

    assert _check(tmp_path) == 1

    assert "leading zeros" in caplog.text
    assert _files(_out(tmp_path)) == before


def test_rows_that_match_no_session_wait(tmp_path):
    _image(tmp_path / "bids", "0051456")
    _image(tmp_path / "bids", "02")
    assert _check(tmp_path) == 0
    _add_row(tmp_path, "51456", "n/a", "", "", "", "", "no", "yes")
    # The check writes the id with its sub-, as in every row.
    before = [{**row, "participant_id": "sub-51456"} for row in _rows(tmp_path)]

    assert _check(tmp_path) == 3

    summary = _summary(tmp_path)
    assert ("Sessions in the table that match no session of the dataset: 1 "
            "(sub-51456)\n") in summary
    assert ("Correct or delete the rows of sub-51456 in input_choices.tsv, or "
            "restore the session's folder") in summary
    assert "still needs a decision" not in summary
    assert "No session needs a decision" not in summary
    page = (_out(tmp_path) / "index.html").read_text()
    assert "no session of the dataset matches this row" in page
    assert "run the check for this subject" not in page
    assert _rows(tmp_path) == before
    # Another subject's check keeps the row and names it too.
    assert _check(tmp_path, "--participant-label", "02") == 3
    assert _rows(tmp_path) == before
    assert "(sub-51456)" in _summary(tmp_path)


def test_one_subject_check_waits_for_its_own_unmatched_rows(tmp_path):
    _image(tmp_path / "bids", "01", session="01")
    assert _check(tmp_path) == 0
    _add_row(tmp_path, "sub-01", "ses-1", "", "", "", "", "no", "yes")

    assert _check(tmp_path, "--participant-label", "01") == 3

    assert "(sub-01 ses-1)" in _summary(tmp_path)


def test_a_decision_survives_a_time_without_the_folder(tmp_path):
    _image(tmp_path / "bids", "02")
    _two_runs(tmp_path / "bids", "01")
    assert _check(tmp_path) == 3
    _edit(tmp_path, "01", 1, use="no")
    _edit(tmp_path, "01", 2, use="yes")
    assert _check(tmp_path) == 0
    before = _rows(tmp_path)
    (tmp_path / "bids" / "sub-01").rename(tmp_path / "away")

    assert _check(tmp_path) == 3
    assert _rows(tmp_path) == before
    (tmp_path / "away").rename(tmp_path / "bids" / "sub-01")

    assert _check(tmp_path) == 0
    assert _rows(tmp_path) == before


def test_yes_on_another_row_does_not_confirm_the_marked_image(tmp_path, caplog):
    _two_runs(tmp_path / "bids")
    assert _check(tmp_path) == 3
    _edit(tmp_path, "01", 2, reviewed="yes")  # and use was not moved
    before = _files(_out(tmp_path))

    assert _check(tmp_path) == 1

    assert _files(_out(tmp_path)) == before
    assert "reviewed is yes only on" in caplog.text


@pytest.mark.parametrize("options", [(), ("--accept-default-inputs",)])
def test_table_that_is_a_link_without_content_is_left_alone(tmp_path, caplog, options):
    _two_runs(tmp_path / "bids")
    _table(tmp_path).parent.mkdir(parents=True)
    _table(tmp_path).symlink_to("no-such-object")

    assert _check(tmp_path, *options) == 1

    assert _table(tmp_path).is_symlink()
    assert os.readlink(_table(tmp_path)) == "no-such-object"
    assert os.listdir(_out(tmp_path)) == ["input_choices.tsv"]
    assert "datalad get" in caplog.text


@pytest.mark.parametrize("participant, session, filename, name", [
    ("sub-012", "n/a", "sub-012/anat/sub-012_T1w.nii.gz", "sub-012"),
    ("1", "n/a", "n/a", "sub-1"),
    ("1", "n/a", "", "sub-1"),
    ("sub-01", "ses-1", "", "sub-01 ses-1"),
], ids=["id_and_filename", "filename_n/a", "filename_blank", "session"])
def test_one_subject_check_names_rows_of_others_that_match_no_session(
        tmp_path, participant, session, filename, name):
    _image(tmp_path / "bids", "01")
    _image(tmp_path / "bids", "02")
    assert _check(tmp_path) == 0
    _add_row(tmp_path, participant, session, filename, "", "", "", "no", "yes")

    for options in (("--participant-label", "02"), ()):
        assert _check(tmp_path, *options) == 3
        summary = _summary(tmp_path)
        assert ("Sessions in the table that match no session of the dataset: 1 "
                f"({name})\n") in summary
        assert "Sessions of other subjects" not in summary


def test_one_subject_check_ignores_untouched_rows_of_a_missing_session(tmp_path):
    _two_runs(tmp_path / "bids", "01")
    _image(tmp_path / "bids", "02")
    assert _check(tmp_path) == 3
    before = _rows(tmp_path)
    (tmp_path / "bids" / "sub-01").rename(tmp_path / "away")

    assert _check(tmp_path, "--participant-label", "02") == 0
    assert _rows(tmp_path) == before
    assert "match no session" not in _summary(tmp_path)
    assert "still waiting" not in _summary(tmp_path)

    assert _check(tmp_path) == 0
    assert _rows(tmp_path) == []


def test_one_subject_check_ignores_bulk_rows_of_a_missing_session(tmp_path):
    _two_runs(tmp_path / "bids", "01")
    _image(tmp_path / "bids", "02")
    assert _check(tmp_path, "--accept-default-inputs") == 0
    before = _rows(tmp_path)
    (tmp_path / "bids" / "sub-01").rename(tmp_path / "away")

    assert _check(tmp_path, "--participant-label", "02") == 0
    assert _rows(tmp_path) == before

    assert _check(tmp_path) == 0
    assert _rows(tmp_path) == []
    assert "so its rows were removed" in _summary(tmp_path)
