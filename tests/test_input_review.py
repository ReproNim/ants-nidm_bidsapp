"""Which sessions have an unclear choice of anatomical image."""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.antspy import input_review  # noqa: E402
from src.antspy.input_review import (  # noqa: E402
    BLOCKING, FLAGS, MAX_EXTENT_MM, MIN_EXTENT_MM, review_dataset, review_session)
from src.antspy.inputs import choose_anat_input, read_geometry  # noqa: E402

# (voxel size in mm, shape); both have an extent of 120 mm.
GOOD = ((2.0, 2.0, 2.0), (60, 60, 60))
COARSE = ((4.0, 4.0, 4.0), (30, 30, 30))


def _name(short):
    """sub-01_<short>; a name without an extension gets _T1w.nii.gz added."""
    if short.endswith((".nii", ".nii.gz")):
        return f"sub-01_{short}"
    return f"sub-01_{short}_T1w.nii.gz" if short else "sub-01_T1w.nii.gz"


def _image(anat, short, spec=GOOD):
    import nibabel as nib
    import numpy as np
    anat.mkdir(parents=True, exist_ok=True)
    path = anat / _name(short)
    if spec == "missing":
        path.symlink_to(anat / "no-such-object")
    elif spec == "damaged":
        path.write_bytes(b"not a nifti image" * 100)
    else:
        voxel, shape = spec
        affine = np.diag([*voxel, *[1.0] * (4 - len(voxel))])
        nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), affine), str(path))
    return path


# id: (images, flags, default); the name "" is the plain sub-01_T1w.nii.gz.
CASES = {
    "two_runs": ([("run-1", GOOD), ("run-2", GOOD)], ("several_runs",), "run-1"),
    "two_recs": ([("rec-a", GOOD), ("rec-b", GOOD)], ("several_variants",), "rec-a"),
    "recs_and_runs": ([("rec-a_run-1", GOOD), ("rec-b_run-2", GOOD)],
                      ("several_variants",), "rec-a_run-1"),
    "two_acqs": ([("acq-a", GOOD), ("acq-b", GOOD)], ("several_variants",), "acq-a"),
    "two_extensions": ([("T1w.nii", GOOD), ("T1w.nii.gz", GOOD)],
                       ("several_variants",), "T1w.nii"),
    "same_run_number": ([("run-1", GOOD), ("run-01", GOOD)], ("several_variants",), "run-01"),
    "plain_and_acq": ([("", GOOD), ("acq-hires", GOOD)], (), ""),
    "plain_and_run": ([("", GOOD), ("run-2", GOOD)], ("several_runs",), ""),
    "coarse_variant": ([("run-1", GOOD), ("run-2", COARSE)], (), "run-1"),
    "contrast": ([("ce-gad", GOOD)], ("contrast",), "ce-gad"),
    "short_axis": ([("", ((2.0, 2.0, 2.0), (60, 60, 30)))], ("odd_dimensions",), ""),
    "long_axis": ([("", ((2.0, 2.0, 2.0), (60, 201, 60)))], ("odd_dimensions",), ""),
    "extent_limits": ([("", ((2.0, 2.0, 2.0), (50, 200, 60)))], (), ""),
    "two_axes": ([("", ((2.0, 2.0), (60, 60)))], ("odd_dimensions",), ""),
    "damaged_run": ([("", GOOD), ("run-2", "damaged")], ("unreadable",), ""),
    "only_damaged": ([("", "damaged")], ("unreadable",), ""),
    "only_acq": ([("acq-mprage", GOOD)], ("only_acq",), "acq-mprage"),
    "only_coarse": ([("", COARSE)], ("no_usable_image",), None),
    "only_t2w": ([("T2w.nii.gz", GOOD)], ("no_usable_image",), None),
    "missing_runs": ([("run-1", "missing"), ("run-2", "missing")], ("several_runs",), "run-1"),
    "one_missing": ([("", "missing")], (), ""),
    "several_flags": ([("ce-gad_run-1", GOOD), ("ce-gad_run-2", GOOD), ("run-3", "damaged")],
                      ("several_runs", "contrast", "unreadable"), "ce-gad_run-1"),
}


def _session(tmp_path, images):
    for name, spec in images:
        _image(tmp_path / "sub-01" / "anat", name, spec)


@pytest.mark.parametrize("images, flags, default", CASES.values(), ids=CASES.keys())
def test_flags_and_default(tmp_path, images, flags, default):
    _session(tmp_path, images)
    review = review_session(tmp_path, "01")
    assert review.flags == flags
    assert (review.default and review.default.name) == (None if default is None else _name(default))
    assert review.needs_decision == any(f != "only_acq" for f in flags)


@pytest.mark.parametrize("images", [c[0] for c in CASES.values()], ids=CASES.keys())
def test_default_matches_choose_anat_input(tmp_path, images):
    _session(tmp_path, images)
    for limit in (2.0, 5.0, None):
        chosen = choose_anat_input(tmp_path, "01", max_voxel_size=limit).chosen
        assert review_session(tmp_path, "01", max_voxel_size=limit).default == chosen


def test_flag_codes_and_limits():
    assert FLAGS == ("several_runs", "several_variants", "contrast", "odd_dimensions",
                     "unreadable", "no_usable_image", "only_acq")
    assert BLOCKING == FLAGS[:-1]
    assert (MIN_EXTENT_MM, MAX_EXTENT_MM) == (100.0, 400.0)


def test_candidates_and_tied_images(tmp_path):
    anat = tmp_path / "sub-01" / "anat"
    run1 = _image(anat, "run-1", "missing")
    run2 = _image(anat, "run-2")
    run3 = _image(anat, "run-3", COARSE)
    run4 = _image(anat, "run-4", "damaged")
    acq = _image(anat, "acq-x")
    review = review_session(tmp_path, "01")
    assert (review.subject, review.session) == ("01", None)
    assert [(c.path, c.status, c.voxel_size, c.extent) for c in review.candidates] == [
        (run1, "not_downloaded", None, None),
        (run2, "ok", (2.0, 2.0, 2.0), (120.0, 120.0, 120.0)),
        (run3, "too_coarse", (4.0, 4.0, 4.0), (120.0, 120.0, 120.0)),
        (run4, "unreadable", None, None),
        (acq, "ok", (2.0, 2.0, 2.0), (120.0, 120.0, 120.0))]
    assert review.tied == (run1, run2)


def test_each_header_is_read_once(tmp_path):
    _session(tmp_path, [("run-1", GOOD), ("run-2", COARSE), ("run-3", "damaged")])
    with patch.object(input_review, "read_geometry", wraps=read_geometry) as read, \
            patch("src.antspy.inputs.read_geometry", side_effect=AssertionError("read again")):
        review_session(tmp_path, "01")
    assert read.call_count == 3


def test_other_suffix(tmp_path):
    _image(tmp_path / "sub-01" / "anat", "T2w.nii.gz")
    assert review_session(tmp_path, "01", suffix="T2w").default.name == "sub-01_T2w.nii.gz"


def _walk_tree(root):
    """Empty files are damaged images, which is enough to see what is walked."""
    for folder, name in [
            ("sub-10/anat", "sub-10_T1w.nii.gz"),
            ("sub-2/ses-10/anat", "sub-2_ses-10_T1w.nii.gz"),
            ("sub-2/ses-9/anat", "sub-2_ses-9_T1w.nii.gz"),
            ("sub-3/anat", "sub-3_T1w.nii.gz"),
            ("sub-3/ses-1/anat", "sub-3_ses-1_T1w.nii.gz"),
            ("sub-4/func", "sub-4_bold.nii.gz"),
            ("sub-2/ses-11/func", "sub-2_ses-11_bold.nii.gz"),
            ("sub-5_old/anat", "sub-5_old_T1w.nii.gz"),
            ("sub-10/ses-a.bak/anat", "x_T1w.nii.gz"),
            ("derivatives/sub-6/anat", "sub-6_T1w.nii.gz")]:
        (root / folder).mkdir(parents=True, exist_ok=True)
        (root / folder / name).write_bytes(b"")
    (root / "sub-7").write_bytes(b"")  # a file, not a subject folder


def test_dataset_walk(tmp_path):
    _walk_tree(tmp_path)
    reviews, without_anat = review_dataset(tmp_path)
    assert [(r.subject, r.session) for r in reviews] == [
        ("2", "9"), ("2", "10"), ("3", None), ("3", "1"), ("10", None)]
    assert all(len(r.candidates) == 1 for r in reviews)
    assert without_anat == ["sub-2_ses-11", "sub-4"]


def test_subject_filter(tmp_path):
    _walk_tree(tmp_path)
    reviews, without_anat = review_dataset(tmp_path, subject="2")
    assert [(r.subject, r.session) for r in reviews] == [("2", "9"), ("2", "10")]
    assert without_anat == ["sub-2_ses-11"]
    assert review_dataset(tmp_path, subject="99") == ([], [])


def test_dataset_passes_suffix_and_limit_on(tmp_path):
    _image(tmp_path / "sub-01" / "anat", "T2w.nii.gz", COARSE)
    (review,), _ = review_dataset(tmp_path, suffix="T2w", max_voxel_size=5.0)
    assert review.default.name == "sub-01_T2w.nii.gz"
