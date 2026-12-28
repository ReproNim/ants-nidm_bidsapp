"""The page that shows a session's candidate images side by side."""
import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.antspy import input_page  # noqa: E402
from src.antspy.input_choices import merge_choices  # noqa: E402
from src.antspy.input_page import draw_slices, write_page  # noqa: E402
from src.antspy.input_review import review_session  # noqa: E402

SHAPE = (20, 24, 16)


def _array(shape=SHAPE):
    import numpy as np
    return np.arange(np.prod(shape), dtype=np.float32).reshape(shape)


def _save(path, data=None, affine=None):
    import nibabel as nib
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _array() if data is None else data
    nib.save(nib.Nifti1Image(data, np.eye(4) if affine is None else affine), str(path))
    return path


def _anat(bids, subject="01", run=1, ext=".nii.gz"):
    return bids / f"sub-{subject}" / "anat" / f"sub-{subject}_run-{run}_T1w{ext}"


def _two_runs(bids, subject="01"):
    return [_save(_anat(bids, subject, run)) for run in (1, 2)]


def _reviews_and_table(bids, *subjects):
    reviews = [review_session(bids, s) for s in subjects or ("01",)]
    return reviews, merge_choices(reviews, {})[0]


def _page(tmp_path, table, reviews, **options):
    path = write_page(tmp_path / "out", table, reviews, bids_dir=tmp_path / "bids",
                      **options)
    assert path == tmp_path / "out" / "index.html"
    return path.read_text(encoding="utf-8")


def _figures(page):
    """The text of each candidate's box, in page order."""
    return re.findall(r"<figure>.*?</figure>", page, re.S)


def _pictures(tmp_path):
    folder = tmp_path / "out" / "pictures"
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def _pixels(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        assert image.mode == "L"
        return np.array(image)


def test_page_shows_every_candidate_and_marks_the_default(tmp_path):
    _two_runs(tmp_path / "bids")
    reviews, table = _reviews_and_table(tmp_path / "bids")

    page = _page(tmp_path, table, reviews)

    first, second = _figures(page)
    for figure, run, default in ((first, 1, "yes"), (second, 2, "no")):
        name = f"sub-01_run-{run}_T1w.nii.gz"
        assert f"sub-01/anat/{name}" in figure
        assert f'src="pictures/sub-01/anat/{name}.png"' in figure
        assert "Voxel size (mm): 1 x 1 x 1" in figure
        assert "Flag: several_runs" in figure
        assert f"Default: {default}" in figure
        assert f"Use: {default}" in figure
        assert "Reviewed: no" in figure
    assert "<h2>sub-01</h2>" in page
    assert _pictures(tmp_path) == ["sub-01/anat/sub-01_run-1_T1w.nii.gz.png",
                                   "sub-01/anat/sub-01_run-2_T1w.nii.gz.png"]
    order = [page.index(text) for text in (
        "These pictures show participants&#x27; faces and brains. Treat this folder "
        "like the raw data and do not publish it.",
        "The slices are not aligned to each other, so they show about the same "
        "place, not exactly the same.",
        "The default is the first image by the naming rule. It is not a quality "
        "judgment.",
        "To use the default",
        "To use another image: move the yes in the use column to its row and set "
        "reviewed to yes on that row.",
        "To leave a session out",
        "If reviewed says changed, check which image is marked, then set reviewed "
        "to yes on the marked image&#x27;s row.",
        "<h2>")]
    assert order == sorted(order)


def test_nii_and_nii_gz_get_their_own_pictures(tmp_path):
    for ext in (".nii", ".nii.gz"):
        _save(_anat(tmp_path / "bids", ext=ext))
    reviews, table = _reviews_and_table(tmp_path / "bids")

    _page(tmp_path, table, reviews)

    assert _pictures(tmp_path) == ["sub-01/anat/sub-01_run-1_T1w.nii.gz.png",
                                   "sub-01/anat/sub-01_run-1_T1w.nii.png"]


def test_names_are_escaped(tmp_path, monkeypatch):
    _two_runs(tmp_path / "bids")
    reviews, table = _reviews_and_table(tmp_path / "bids")
    typed = dict(table["01", None][0], filename='sub-01/a"&b/<i>.nii.gz', use="no")
    table["01", None].append(typed)

    def fail(image_path, png_path):
        raise RuntimeError("<script>")

    monkeypatch.setattr(input_page, "draw_slices", fail)
    page = _page(tmp_path, table, reviews)

    assert "could not be drawn: &lt;script&gt;" in page
    assert "<script" not in page
    assert "sub-01/a&quot;&amp;b/&lt;i&gt;.nii.gz" in page
    assert "<i>" not in page
    assert "not an image of this session" in _figures(page)[2]


def test_page_has_no_scripts_or_outside_links(tmp_path):
    _two_runs(tmp_path / "bids")
    _anat(tmp_path / "bids", run=3).write_bytes(b"not a nifti image" * 100)
    reviews, table = _reviews_and_table(tmp_path / "bids")

    page = _page(tmp_path, table, reviews)

    for outside in ("<script", "http:", "https:", "//"):
        assert outside not in page


def test_one_bad_image_does_not_stop_the_page(tmp_path):
    bids = tmp_path / "bids"
    _save(_anat(bids, run=1, ext=".nii"))
    cut = _save(_anat(bids, run=2, ext=".nii"))
    reviews, table = _reviews_and_table(bids)
    _page(tmp_path, table, reviews)
    # The header is whole, so the image still counts as usable.
    cut.write_bytes(cut.read_bytes()[:400])

    reviews, table = _reviews_and_table(bids)
    page = _page(tmp_path, table, reviews)

    good, bad = _figures(page)
    assert 'src="pictures/sub-01/anat/sub-01_run-1_T1w.nii.png"' in good
    assert "could not be drawn: " in bad
    assert "<img" not in bad  # the picture of the earlier run is out of date
    assert str(tmp_path) not in bad


def test_images_without_a_picture_say_why(tmp_path):
    bids = tmp_path / "bids"
    first = _save(_anat(bids, run=1))
    second = _save(_anat(bids, run=2))
    third = _save(_anat(bids, run=3))
    reviews, table = _reviews_and_table(bids)
    _page(tmp_path, table, reviews)
    first.unlink()
    first.symlink_to(first.parent / "no-such-object")
    second.write_bytes(b"not a nifti image" * 100)
    import numpy as np
    _save(third, affine=np.diag([4.0, 4.0, 4.0, 1.0]))

    reviews, table = _reviews_and_table(bids)
    missing, damaged, coarse = _figures(_page(tmp_path, table, reviews))

    assert "not downloaded" in missing
    assert "could not be drawn: the file is damaged" in damaged
    assert "voxels too large" in coarse
    assert "<img" not in missing + damaged + coarse


def test_session_with_no_image_says_so(tmp_path):
    (tmp_path / "bids" / "sub-01" / "anat").mkdir(parents=True)
    reviews, table = _reviews_and_table(tmp_path / "bids")

    (figure,) = _figures(_page(tmp_path, table, reviews))

    assert "This session has no image." in figure
    assert "Flag: no_usable_image" in figure
    assert "not an image of this session" not in figure


def test_no_pictures_writes_no_png(tmp_path):
    _two_runs(tmp_path / "bids")
    reviews, table = _reviews_and_table(tmp_path / "bids")

    page = _page(tmp_path, table, reviews, pictures=False)

    assert page.count("skipped (--no-pictures)") == 2
    assert "<img" not in page
    assert not (tmp_path / "out" / "pictures").exists()

    _page(tmp_path, table, reviews)
    for subject_reviews in (reviews, []):  # reviewed, and left from an earlier run
        assert "<img" not in _page(tmp_path, table, subject_reviews, pictures=False)


def test_subject_limit_keeps_other_pictures(tmp_path):
    bids = tmp_path / "bids"
    _two_runs(bids, "01")
    _two_runs(bids, "02")
    reviews, table = _reviews_and_table(bids, "01", "02")
    _page(tmp_path, table, reviews)
    other = tmp_path / "out" / "pictures" / "sub-02/anat/sub-02_run-1_T1w.nii.gz.png"
    before = other.stat().st_mtime_ns

    page = _page(tmp_path, table, reviews[:1], subject="01")

    assert other.stat().st_mtime_ns == before
    assert page.count("<img") == 4

    other.unlink()
    page = _page(tmp_path, table, reviews[:1], subject="01")
    assert "no picture; run the check for this subject" in _figures(page)[2]
    assert not other.exists()


def test_hand_typed_name_of_another_subject_is_not_looked_up(tmp_path):
    bids = tmp_path / "bids"
    _two_runs(bids, "01")
    _two_runs(bids, "02")
    reviews, table = _reviews_and_table(bids, "01", "02")
    _page(tmp_path, table, reviews)
    table["02", None][0]["filename"] = "sub-01/anat/sub-01_run-1_T1w.nii.gz"
    table["02", None][1]["filename"] = "x" * 500

    page = _page(tmp_path, table, reviews[:1], subject="01")

    for figure in _figures(page)[2:]:
        assert "not an image of this session" in figure
        assert "<img" not in figure


def test_slices_keep_proportions(tmp_path):
    import numpy as np
    data = np.full((40, 50, 20), 100, dtype=np.float32)
    data[:5] = 50  # outside the middle sagittal slice
    path = _save(tmp_path / "a.nii.gz", data, np.diag([1.0, 1.0, 2.0, 1.0]))

    draw_slices(path, tmp_path / "a.png")

    pixels = _pixels(tmp_path / "a.png")
    # 40 x 50 x 40 mm at 256 px for 50 mm, with 4 px between the slices
    assert pixels.shape == (256, 256 + 4 + 205 + 4 + 205)
    sagittal = pixels[:, :256]
    assert (sagittal == 255).all(axis=1).sum() == 205


def test_slices_are_upright_in_any_stored_orientation(tmp_path):
    import nibabel as nib
    import numpy as np
    data = np.zeros((40, 40, 40), dtype=np.float32)
    data[10:30, 25:38, 15:38] = 100  # front, mostly in the upper half
    image = nib.Nifti1Image(data, np.eye(4))
    flipped = image.as_reoriented(nib.orientations.ornt_transform(
        nib.orientations.io_orientation(image.affine),
        nib.orientations.axcodes2ornt(("I", "P", "L"))))
    for name, stored in (("ras", image), ("ipl", flipped)):
        nib.save(stored, str(tmp_path / f"{name}.nii.gz"))
        draw_slices(tmp_path / f"{name}.nii.gz", tmp_path / f"{name}.png")

    ras = _pixels(tmp_path / "ras.png")
    assert np.array_equal(ras, _pixels(tmp_path / "ipl.png"))
    sagittal, coronal, axial = ras[:, :256], ras[:, 260:516], ras[:, 520:]
    rows, columns = np.nonzero(sagittal > 128)
    assert rows.mean() < 128 < columns.mean()  # top up, front to the right
    assert np.nonzero(axial > 128)[0].mean() < 128  # front up
    assert not (coronal > 128).any()  # the middle coronal slice misses the block


def test_flat_nan_and_4d_images_are_drawn(tmp_path):
    import numpy as np
    flat = _save(tmp_path / "flat.nii.gz", np.full(SHAPE, 7, dtype=np.float32))
    holes = _array()
    holes[:, :, 8] = np.nan
    holes[10] = np.inf
    holes = _save(tmp_path / "holes.nii.gz", holes)
    series = _save(tmp_path / "series.nii.gz",
                   np.stack([_array(), np.zeros(SHAPE, dtype=np.float32)], axis=3))
    single = _save(tmp_path / "single.nii.gz")

    for path in (flat, holes, series, single):
        draw_slices(path, path.with_suffix(".png"))

    assert not _pixels(flat.with_suffix(".png")).any()
    assert _pixels(holes.with_suffix(".png")).max() == 255
    assert np.array_equal(_pixels(series.with_suffix(".png")),
                          _pixels(single.with_suffix(".png")))


def test_two_dimensional_image_is_refused(tmp_path):
    path = _save(tmp_path / "flat.nii.gz", _array((20, 24)))

    with pytest.raises(ValueError, match="three dimensions"):
        draw_slices(path, tmp_path / "flat.png")


def test_interrupted_write_leaves_no_half_file(tmp_path, monkeypatch):
    path = _save(tmp_path / "a.nii.gz")

    def interrupt(source, target):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        draw_slices(path, tmp_path / "out" / "a.png")
    with pytest.raises(KeyboardInterrupt):
        write_page(tmp_path / "out", {}, [], bids_dir=tmp_path)

    assert list((tmp_path / "out").iterdir()) == []


@pytest.mark.parametrize("pictures", [True, False])
def test_out_of_date_pictures_are_removed(tmp_path, pictures):
    bids = tmp_path / "bids"
    first = _save(_anat(bids, run=1))
    second = _save(_anat(bids, run=2))
    third = _save(_anat(bids, run=3))
    fourth = _save(_anat(bids, run=4))
    _two_runs(bids, "02")
    reviews, table = _reviews_and_table(bids, "01", "02")
    _page(tmp_path, table, reviews)
    (tmp_path / "out" / "pictures" / "notes.png").write_bytes(b"not ours")
    first.write_bytes(b"not a nifti image" * 100)
    second.unlink()
    second.symlink_to(second.parent / "no-such-object")
    import numpy as np
    _save(third, affine=np.diag([4.0, 4.0, 4.0, 1.0]))

    reviews, table = _reviews_and_table(bids, "01")
    # A row the user deleted still loses its old picture.
    del table["01", None][1]
    _page(tmp_path, table, reviews, subject="01", pictures=pictures)

    # Without pictures, the unchanged fourth image was not checked either.
    drawn = [f"sub-01/anat/{fourth.name}.png"] if pictures else []
    kept = ["notes.png", *drawn,
            "sub-02/anat/sub-02_run-1_T1w.nii.gz.png",
            "sub-02/anat/sub-02_run-2_T1w.nii.gz.png"]
    assert _pictures(tmp_path) == sorted(kept)

    reviews, table = _reviews_and_table(bids, "01", "02")
    page = _page(tmp_path, table, reviews[1:], subject="02")
    for figure in _figures(page)[:3]:
        assert "no picture; run the check for this subject" in figure


def test_picture_of_an_image_that_now_fails_to_draw_is_removed(tmp_path):
    bids = tmp_path / "bids"
    _save(_anat(bids, run=1, ext=".nii"))
    cut = _save(_anat(bids, run=2, ext=".nii"))
    reviews, table = _reviews_and_table(bids)
    _page(tmp_path, table, reviews)
    cut.write_bytes(cut.read_bytes()[:400])

    reviews, table = _reviews_and_table(bids)
    _page(tmp_path, table, reviews)

    assert _pictures(tmp_path) == ["sub-01/anat/sub-01_run-1_T1w.nii.png"]


def test_small_bright_block_is_not_drawn_black(tmp_path):
    import numpy as np
    data = np.full((40, 40, 40), 10, dtype=np.float32)
    data[19:22, 19:22, 19:22] = 50  # under 1% of each slice
    path = _save(tmp_path / "a.nii.gz", data)

    draw_slices(path, tmp_path / "a.png")

    pixels = _pixels(tmp_path / "a.png")
    assert pixels.max() == 255
    assert pixels.min() == 0


def test_misplaced_file_does_not_share_a_picture(tmp_path):
    bids = tmp_path / "bids"
    name = "sub-01_ses-2_T1w.nii.gz"
    misplaced = _save(bids / "sub-01" / "anat" / name)
    session = _save(bids / "sub-01" / "ses-2" / "anat" / name, _array()[::-1].copy())
    reviews = [review_session(bids, "01"), review_session(bids, "01", "2")]
    table = merge_choices(reviews, {})[0]

    first, second = _figures(_page(tmp_path, table, reviews))

    for figure, source, link in (
            (first, misplaced, f"pictures/sub-01/anat/{name}.png"),
            (second, session, f"pictures/sub-01/ses-2/anat/{name}.png")):
        assert f'src="{link}"' in figure
        draw_slices(source, tmp_path / "expected.png")
        assert (tmp_path / "out" / link).read_bytes() == (tmp_path / "expected.png").read_bytes()


def test_no_pictures_removes_the_reviewed_sessions_pictures(tmp_path):
    bids = tmp_path / "bids"
    _two_runs(bids, "01")
    _two_runs(bids, "02")
    reviews, table = _reviews_and_table(bids, "01", "02")
    _page(tmp_path, table, reviews)

    _page(tmp_path, table, reviews[:1], subject="01", pictures=False)

    assert _pictures(tmp_path) == ["sub-02/anat/sub-02_run-1_T1w.nii.gz.png",
                                   "sub-02/anat/sub-02_run-2_T1w.nii.gz.png"]


def _raising(make_error):
    def fail(image_path, png_path):
        raise make_error(image_path, png_path)
    return fail


FAILURES = {
    "no_text": (lambda image, png: MemoryError(), "MemoryError"),
    "write_error": (lambda image, png: OSError(28, "No space left on device",
                                               str(png.parent / ".0.tmp")),
                    "No space left on device"),
    "path_in_text": (lambda image, png: RuntimeError(
        f"cannot write {png.parent}/.0.tmp from {image}, see /somewhere/else/log"),
        "cannot write pictures/sub-01/anat/.0.tmp from sub-01/anat/"),
}


@pytest.mark.parametrize("make_error, shown", FAILURES.values(), ids=FAILURES.keys())
def test_drawing_failure_is_logged_and_shows_no_folder(
        tmp_path, monkeypatch, caplog, make_error, shown):
    _two_runs(tmp_path / "bids")
    reviews, table = _reviews_and_table(tmp_path / "bids")
    monkeypatch.setattr(input_page, "draw_slices", _raising(make_error))

    with caplog.at_level("WARNING", logger="ants-nidm"):
        page = _page(tmp_path, table, reviews)

    assert f"could not be drawn: {shown}" in _figures(page)[0]
    assert str(tmp_path) not in page
    assert "/somewhere" not in page
    messages = [r.getMessage() for r in caplog.records
                if r.name == "ants-nidm" and r.levelname == "WARNING"]
    assert len(messages) == 2
    assert any("sub-01/anat/sub-01_run-1_T1w.nii.gz" in m
               and type(make_error(Path("a"), Path("b"))).__name__ in m
               for m in messages)


def test_folder_that_cannot_hold_pictures_does_not_stop_the_page(tmp_path):
    _two_runs(tmp_path / "bids")
    reviews, table = _reviews_and_table(tmp_path / "bids")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "pictures").write_bytes(b"in the way")

    page = _page(tmp_path, table, reviews)

    assert page.count("could not be drawn: ") == 2
    assert str(tmp_path) not in page
