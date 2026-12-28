"""What a job does with the choices table: the image, the warnings, the stop."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.antspy.input_choices import merge_choices
from src.antspy.input_review import review_session
from src.antspy.job_input import earlier_outputs, resolve_job_input, warning_text


def _image(bids, name="", subject="01", session=None, voxel=2.0, side=100):
    """A cube of ``side`` mm. ``name`` is what follows the subject and session."""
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
    n = round(side / voxel)
    nib.save(nib.Nifti1Image(np.zeros((n,) * 3, dtype=np.uint8),
                             np.diag([voxel, voxel, voxel, 1.0])), str(path))
    return path


def _missing(path):
    path.unlink()
    path.symlink_to(path.with_name("no-such-object"))


def _two_runs(bids):
    return [_image(bids, f"run-{run}") for run in (1, 2)]


def _rows(bids, **options):
    """The rows the check writes for sub-01."""
    table, _ = merge_choices([review_session(bids, "01")], {}, **options)
    return table["01", None]


def _resolve(bids, rows=None):
    return resolve_job_input(review_session(bids, "01"), rows, bids)


def _set(rows, run, **cells):
    (row,) = [r for r in rows if f"_run-{run}_" in r["filename"]]
    row.update(cells)


def _used(job):
    return job.choice.chosen.name


NOBODY = ("2 T1w images differ only in their run number, and no choice was "
          "given.")


# The rows of the jobs table in the design.

def test_nothing_unclear_and_no_row(tmp_path):
    _image(tmp_path)

    job = _resolve(tmp_path)

    assert (_used(job), job.decided_by, job.warnings, job.problem, job.left_out) == (
        "sub-01_T1w.nii.gz", "default", [], None, False)


def test_flagged_without_a_row(tmp_path):
    _two_runs(tmp_path)

    job = _resolve(tmp_path)

    assert (_used(job), job.decided_by, job.warnings, job.problem) == (
        "sub-01_run-1_T1w.nii.gz", "default", [NOBODY], None)
    assert job.flags == ("several_runs",)
    assert [p.name for p in job.choice.not_used] == ["sub-01_run-2_T1w.nii.gz"]


def test_default_not_reviewed(tmp_path):
    _two_runs(tmp_path)

    job = _resolve(tmp_path, _rows(tmp_path))

    assert (_used(job), job.decided_by, job.warnings, job.problem) == (
        "sub-01_run-1_T1w.nii.gz", "default", [NOBODY], None)


def test_default_accepted_in_bulk(tmp_path):
    _two_runs(tmp_path)

    job = _resolve(tmp_path, _rows(tmp_path, accept_default=True))

    assert (_used(job), job.decided_by, job.problem) == (
        "sub-01_run-1_T1w.nii.gz", "bulk", None)
    assert job.warnings == [
        "2 T1w images differ only in their run number. The default was accepted "
        "for the whole dataset at once."]


def test_default_reviewed(tmp_path):
    _two_runs(tmp_path)
    rows = _rows(tmp_path)
    for run in (1, 2):
        _set(rows, run, reviewed="yes")

    job = _resolve(tmp_path, rows)

    assert (_used(job), job.decided_by, job.warnings, job.problem) == (
        "sub-01_run-1_T1w.nii.gz", "user", [], None)


def test_user_chose_another_image(tmp_path):
    _two_runs(tmp_path)
    rows = _rows(tmp_path)
    _set(rows, 1, use="no")
    _set(rows, 2, use="yes")

    job = _resolve(tmp_path, rows)

    assert (_used(job), job.decided_by, job.warnings, job.problem) == (
        "sub-01_run-2_T1w.nii.gz", "user", [], None)
    assert [p.name for p in job.choice.not_used] == ["sub-01_run-1_T1w.nii.gz"]
    assert job.flags == ("several_runs",)


def test_folder_holds_an_image_the_table_does_not_list(tmp_path):
    _two_runs(tmp_path)
    rows = _rows(tmp_path)
    for run in (1, 2):
        _set(rows, run, reviewed="yes")
    _image(tmp_path, "run-3")

    job = _resolve(tmp_path, rows)

    assert (_used(job), job.decided_by, job.problem) == (
        "sub-01_run-1_T1w.nii.gz", "user", None)
    assert job.warnings == [
        "The folder holds images the choices table does not list: "
        "sub-01/anat/sub-01_run-3_T1w.nii.gz. Run --check-inputs again."]


def test_left_out(tmp_path):
    _two_runs(tmp_path)
    rows = _rows(tmp_path)
    _set(rows, 1, use="no", reviewed="yes")

    job = _resolve(tmp_path, rows)

    assert (job.left_out, job.decided_by, job.warnings, job.problem) == (
        True, "user", [], None)


def test_earlier_outputs_of_a_session(tmp_path):
    names = ["anat/sub-01_space-orig_dseg.nii.gz", "stats/sub-01_antsbrainvols.csv",
             "nidm.ttl", "ants_cde.ttl"]
    for name in [*names, "processing_summary.json", "input_warnings.txt",
                 "ses-2/nidm.ttl"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    # A git-annex link whose content is not there is still an output.
    link = tmp_path / "anat" / "annexed.nii.gz"
    link.symlink_to(tmp_path / "no-such-object")

    found = earlier_outputs(tmp_path)

    assert sorted(found) == sorted([link, *(tmp_path / name for name in names)])
    assert earlier_outputs(tmp_path / "nothing") == []


@pytest.mark.parametrize("edits, problem", [
    ({1: {"use": "no"}, 2: {"filename": "sub-01/anat/gone.nii.gz", "use": "yes"}},
     "not an image of this session"),
    ({2: {"use": "yes"}}, "use is yes on 2 rows"),
    ({1: {"use": "no"}}, "no image is marked"),
    ({1: {"use": "no", "reviewed": "changed"}}, "no image is marked"),
    ({2: {"reviewed": "yes"}}, "reviewed is yes only on"),
], ids=["missing_file", "two_images", "unfinished", "changed_without_a_mark",
        "yes_on_another_row"])
def test_rows_that_stop_the_job(tmp_path, edits, problem):
    _two_runs(tmp_path)
    rows = _rows(tmp_path)
    for run, cells in edits.items():
        _set(rows, run, **cells)

    job = _resolve(tmp_path, rows)

    assert job.problem.startswith("sub-01: ")
    assert problem in job.problem
    assert job.warnings == [] and not job.left_out


def test_marked_image_too_coarse_stops_the_job(tmp_path):
    _two_runs(tmp_path)
    rows = _rows(tmp_path)
    _image(tmp_path, "run-1", voxel=4.0)

    assert "too large" in _resolve(tmp_path, rows).problem


def test_changed_with_a_mark_runs_it_and_warns(tmp_path):
    _two_runs(tmp_path)
    rows = _rows(tmp_path)
    _set(rows, 1, use="no", reviewed="changed")
    _set(rows, 2, use="yes", reviewed="changed")

    job = _resolve(tmp_path, rows)

    assert (_used(job), job.problem) == ("sub-01_run-2_T1w.nii.gz", None)
    assert job.warnings == [
        "this session changed after the choice in the table was made, and the "
        "choice was not confirmed."]


def test_default_changed_after_review_uses_the_table(tmp_path):
    _image(tmp_path, "run-2")
    _image(tmp_path, "run-3")
    rows = _rows(tmp_path)
    for row in rows:
        row["reviewed"] = "yes"
    _image(tmp_path, "run-1")

    job = _resolve(tmp_path, rows)

    assert (_used(job), job.decided_by, job.problem) == (
        "sub-01_run-2_T1w.nii.gz", "user", None)
    assert [p.name for p in job.choice.not_used] == [
        "sub-01_run-1_T1w.nii.gz", "sub-01_run-3_T1w.nii.gz"]
    assert "run-1" in job.warnings[0]  # not in the table


# Flags and files.

def test_only_acq_gives_no_warning(tmp_path):
    _image(tmp_path, "acq-mprage")

    job = _resolve(tmp_path)

    assert job.flags == ("only_acq",)
    assert job.warnings == []


def test_the_other_causes(tmp_path):
    _image(tmp_path, "ce-gad", side=60)
    _image(tmp_path, "ce-gad_run-2").write_bytes(b"not a nifti image" * 100)

    job = _resolve(tmp_path)

    ending = ", and no choice was given."
    assert job.warnings == [
        "the image used has a contrast agent label (ce-)" + ending,
        "the image used measures 60 x 60 x 60 mm, outside 100 to 400 mm" + ending,
        "these images have a header that cannot be read: "
        "sub-01/anat/sub-01_ce-gad_run-2_T1w.nii.gz" + ending]


def test_several_versions(tmp_path):
    _image(tmp_path, "rec-a")
    _image(tmp_path, "rec-b")

    assert _resolve(tmp_path).warnings == [
        "2 T1w images rank the same, and only the run number or file name "
        "separates them, and no choice was given."]


def test_no_usable_image_is_left_to_the_segmenter(tmp_path):
    coarse = _image(tmp_path, voxel=4.0)

    job = _resolve(tmp_path)

    assert (job.choice.chosen, job.warnings, job.problem) == (None, [], None)
    assert job.choice.too_coarse == [(coarse, (4.0, 4.0, 4.0))]


def test_a_damaged_default_without_a_table_is_still_tried(tmp_path):
    _image(tmp_path).write_bytes(b"not a nifti image" * 100)

    job = _resolve(tmp_path)

    assert (_used(job), job.problem) == ("sub-01_T1w.nii.gz", None)
    assert job.choice.unreadable == (job.choice.chosen,)


def test_default_choice_is_the_one_choose_anat_input_makes(tmp_path):
    from src.antspy.inputs import choose_anat_input
    _missing(_image(tmp_path, "run-1"))
    _image(tmp_path, "run-2")
    _image(tmp_path, "run-3", voxel=4.0)
    _image(tmp_path, "run-4").write_bytes(b"not a nifti image" * 100)

    assert _resolve(tmp_path).choice == choose_anat_input(
        tmp_path, "01", max_voxel_size=2.0)


def test_only_the_marked_image_has_to_be_downloaded(tmp_path):
    from src.antspy.inputs import missing_downloads
    runs = [_image(tmp_path, f"run-{run}") for run in (1, 2, 3)]
    for path in runs[1:]:
        _missing(path)
    rows = _rows(tmp_path)
    for row in rows:
        row["reviewed"] = "yes"

    # The marked run 1 is there, so the missing ones do not matter.
    assert missing_downloads(_resolve(tmp_path, rows).choice) == []

    _set(rows, 1, use="no")
    _set(rows, 2, use="yes")
    assert missing_downloads(_resolve(tmp_path, rows).choice) == [runs[1]]


# The text of input_warnings.txt.

def test_warning_text_for_five_runs(tmp_path):
    for run in range(1, 6):
        _image(tmp_path, f"run-{run}", "28693", "1")
    review = review_session(tmp_path, "28693", "1")

    text = warning_text("sub-28693 ses-1",
                        resolve_job_input(review, None, tmp_path), tmp_path)

    assert text == (
        "WARNING sub-28693 ses-1: 5 T1w images differ only in their run number, "
        "and no choice was given.\n"
        "Used run-1 (default, lowest run). This is not a quality judgment.\n"
        "Not used: run-2, run-3, run-4, run-5.\n"
        'To choose, see "Choosing the input image" in the README.\n')


def test_warning_text_names_files_when_more_than_the_run_differs(tmp_path):
    _image(tmp_path, "rec-a")
    _image(tmp_path, "rec-b")

    text = warning_text("sub-01", _resolve(tmp_path), tmp_path)

    assert ("Used sub-01/anat/sub-01_rec-a_T1w.nii.gz (default). This is not a "
            "quality judgment.\n"
            "Not used: sub-01/anat/sub-01_rec-b_T1w.nii.gz.\n") in text
    assert str(tmp_path) not in text


def test_warning_text_when_the_user_chose(tmp_path):
    _two_runs(tmp_path)
    rows = _rows(tmp_path)
    _set(rows, 1, use="no")
    _set(rows, 2, use="yes")
    _image(tmp_path, "run-3")

    text = warning_text("sub-01", _resolve(tmp_path, rows), tmp_path)

    assert "Used run-2 (marked in the choices table).\n" in text
    assert "Not used: run-1, run-3.\n" in text
    assert "quality" not in text


def test_warning_text_when_one_run_has_no_number(tmp_path):
    _image(tmp_path)
    _image(tmp_path, "run-2")

    text = warning_text("sub-01", _resolve(tmp_path), tmp_path)

    assert ("Used sub-01/anat/sub-01_T1w.nii.gz (default, lowest run)."
            in text)


# Sessions where no image can be marked, with the rows the check writes.

@pytest.mark.parametrize("make", [
    lambda bids: [_image(bids, f"run-{run}", voxel=4.0) for run in (1, 2)],
    lambda bids: (bids / "sub-01" / "anat").mkdir(parents=True),
    lambda bids: [_image(bids, f"run-{run}").write_bytes(b"not a nifti" * 100)
                  for run in (1, 2)],
], ids=["too_coarse", "no_image", "damaged"])
def test_rows_with_nothing_to_mark_are_as_no_table(tmp_path, make):
    make(tmp_path)
    rows = _rows(tmp_path)
    assert rows and all(row["use"] == "no" for row in rows)

    job = _resolve(tmp_path, rows)

    assert job.problem is None and not job.left_out
    assert job == _resolve(tmp_path)


def test_a_session_with_nothing_to_mark_can_be_left_out(tmp_path):
    _image(tmp_path, voxel=4.0)
    rows = _rows(tmp_path)
    rows[0]["reviewed"] = "yes"

    job = _resolve(tmp_path, rows)

    assert job.left_out and job.problem is None


@pytest.mark.parametrize("accept, decided_by, ending", [
    (False, "default", ", and no choice was given."),
    (True, "bulk", ". The default was accepted for the whole dataset at once."),
])
def test_a_table_default_that_is_no_longer_the_default(tmp_path, accept,
                                                       decided_by, ending):
    _image(tmp_path, "run-2")
    _image(tmp_path, "run-3")
    rows = _rows(tmp_path, accept_default=accept)
    _image(tmp_path, "ce-gad_run-1", side=60)  # ranks after both
    _image(tmp_path, "run-1")  # the new default

    job = _resolve(tmp_path, rows)

    assert (_used(job), job.decided_by) == ("sub-01_run-2_T1w.nii.gz", decided_by)
    assert job.warnings[0] == (
        "this session changed after the choices table was made" + ending)
    assert len(job.warnings) == 2  # and the unlisted images
    assert job.warnings[1].startswith("The folder holds images")
    text = warning_text("sub-01", job, tmp_path)
    assert ("(the default in the choices table). This is not a quality "
            "judgment.\n") in text


def test_left_out_session_names_unlisted_images(tmp_path):
    _two_runs(tmp_path)
    rows = _rows(tmp_path)
    _set(rows, 1, use="no", reviewed="yes")
    _image(tmp_path, "run-3")

    job = _resolve(tmp_path, rows)

    assert job.left_out
    assert job.warnings == [
        "The folder holds images the choices table does not list: "
        "sub-01/anat/sub-01_run-3_T1w.nii.gz. Run --check-inputs again."]
