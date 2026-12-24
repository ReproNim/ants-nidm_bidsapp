"""The page that shows a session's candidate images side by side.

It is one local HTML file with a folder of pictures next to it: the middle
sagittal, coronal and axial slice of each image. It has no scripts and loads
nothing from elsewhere.
"""
import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from .inputs import bids_relative

_HEIGHT = 256  # px, the tallest slice
_MAX_WIDTH = 1024  # px, the widest slice, in case a header gives odd voxel sizes
_GAP = 4  # px between slices
_THREADS = 4

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Candidate images</title>
<style>
body {{ font-family: sans-serif; margin: 2em; }}
.images {{ display: flex; flex-wrap: wrap; gap: 1em; }}
figure {{ margin: 0; padding: 0.5em; border: 1px solid #999; max-width: 100%; }}
img {{ display: block; max-width: 100%; }}
</style>
</head>
<body>
<h1>Candidate images</h1>
<p><strong>These pictures show participants&#x27; faces and brains. Treat this folder like the raw data and do not publish it.</strong></p>
<p>The slices are not aligned to each other, so they show about the same place, not exactly the same.</p>
<p>The default is the first image by the naming rule. It is not a quality judgment.</p>
<p>Make your choices in input_choices.tsv:</p>
<ul>
<li>To use the default: set reviewed to yes on that session&#x27;s rows.</li>
<li>To use another image: move the yes in the use column to its row.</li>
<li>To leave a session out: set use to no on all its rows and reviewed to yes.</li>
</ul>
{sessions}
</body>
</html>
"""


def _write(path, save):
    """Make ``path`` with ``save(temporary path)``, so it is never half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        save(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _middle_slices(image_path):
    """(slice, (row spacing, column spacing)) in the sagittal, coronal and
    axial plane, each with the top of the picture in its first row."""
    import nibabel as nib
    import numpy as np
    image = nib.load(str(image_path))
    if len(image.shape) < 3:
        raise ValueError("the image has fewer than three dimensions")
    first_volume = (slice(None),) * 3 + (0,) * (len(image.shape) - 3)
    volume = np.asarray(image.dataobj[first_volume], dtype=np.float32)
    # Axes now run to the right, to the front and up.
    volume = nib.as_closest_canonical(nib.Nifti1Image(volume, image.affine))
    data = np.asanyarray(volume.dataobj)
    spacing = volume.header.get_zooms()[:3]

    slices = []
    for axis in range(3):
        across, up = (a for a in range(3) if a != axis)
        plane = np.rot90(data.take(data.shape[axis] // 2, axis=axis))
        plane = np.where(np.isfinite(plane), plane, 0)
        slices.append((plane, (float(spacing[up]), float(spacing[across]))))
    return slices


def draw_slices(image_path, png_path):
    """Save the middle slices of an image as one gray picture, in true proportions.

    Raises if the image cannot be read or drawn.
    """
    import numpy as np
    from PIL import Image
    slices = _middle_slices(image_path)

    values = np.concatenate([plane.ravel() for plane, _ in slices])
    low, high = np.percentile(values, (1, 99))
    if high == low:  # nearly all one value: keep what differs visible
        low, high = values.min(), values.max()
    sizes = [(plane.shape[1] * across, plane.shape[0] * up)  # (width, height) in mm
             for plane, (up, across) in slices]
    scale = min(_HEIGHT / max(height for _, height in sizes),
                _MAX_WIDTH / max(width for width, _ in sizes))

    panels = []
    for (plane, _), size in zip(slices, sizes):
        if high > low:
            gray = np.clip((plane - low) / (high - low), 0, 1) * 255
        else:
            gray = np.zeros(plane.shape)
        panels.append(Image.fromarray(gray.round().astype(np.uint8)).resize(
            tuple(max(1, round(mm * scale)) for mm in size), Image.BILINEAR))

    picture = Image.new(
        "L", (sum(p.width for p in panels) + _GAP * (len(panels) - 1),
              max(p.height for p in panels)))
    left = 0
    for panel in panels:
        picture.paste(panel, (left, (picture.height - panel.height) // 2))
        left += panel.width + _GAP
    _write(Path(png_path), lambda path: picture.save(path, format="PNG"))


def _picture_name(filename):
    return f"{PurePosixPath(filename).name}.png"


def _names_session_image(filename, subject, session):
    """Whether a table's filename cell can be an image of this session."""
    folder = f"sub-{subject}/" + (f"ses-{session}/" if session else "") + "anat/"
    prefix = f"sub-{subject}_" + (f"ses-{session}_" if session else "")
    return re.fullmatch(
        re.escape(folder + prefix) + r"[a-zA-Z0-9_-]+\.nii(\.gz)?", filename) is not None


def _draw_all(images, pictures_dir):
    """Draw ``{filename: path}``. Returns ``{filename: why it failed}``."""
    def draw(item):
        filename, path = item
        try:
            draw_slices(path, pictures_dir / _picture_name(filename))
        except Exception as error:
            return filename, str(error).replace(str(path), path.name)
        return filename, None

    with ThreadPoolExecutor(max_workers=_THREADS) as pool:
        return {name: why for name, why in pool.map(draw, images.items()) if why}


def _remove_outdated(reviewed, failed, pictures_dir):
    """Remove the pictures of reviewed images that can no longer be drawn.

    A later run that does not review the session would show them as current.
    """
    for candidates in reviewed.values():
        for name, candidate in candidates.items():
            if candidate.status == "ok" and name not in failed:
                continue
            path = pictures_dir / _picture_name(name)
            if os.path.isfile(path):
                path.unlink()


def _img(filename):
    name = _picture_name(filename)
    return (f'<img src="pictures/{quote(name)}" '
            f'alt="{escape("Slices of " + PurePosixPath(filename).name)}">')


def _figure(row, picture):
    """One candidate's box. ``picture`` is HTML."""
    title = (f"<strong>{escape(row['filename'])}</strong>"
             if row["filename"] != "n/a" else "This session has no image.")
    facts = (("Voxel size (mm)", "voxel_size_mm"), ("Flag", "flag"),
             ("Default", "default"), ("Use", "use"), ("Reviewed", "reviewed"))
    details = "<br>".join(f"{label}: {escape(row[column])}" for label, column in facts)
    return f"<figure><figcaption>{title}<br>{details}</figcaption>{picture}</figure>"


def write_page(out_dir, table, reviews, *, bids_dir, pictures=True, subject=None):
    """Write ``index.html`` and the pictures, and return the page's path.

    ``table`` is as merge_choices returns it, and ``reviews`` are the
    SessionReviews of this run: of every subject, or of ``subject`` only.
    Sessions not reviewed keep the pictures an earlier run drew. Those of
    reviewed images that can no longer be drawn are removed.
    """
    out_dir = Path(out_dir)
    pictures_dir = out_dir / "pictures"

    # {session key: {filename as the table has it: Candidate}}
    reviewed = {
        (review.subject, review.session):
            {bids_relative(c.path, bids_dir): c for c in review.candidates}
        for review in reviews if subject is None or review.subject == subject}

    # (session key, row, filename without a leading "./" and the like)
    rows = [(key, row, PurePosixPath(row["filename"]).as_posix())
            for key, session_rows in table.items() for row in session_rows]

    failed = {}
    if pictures:
        images = {}
        for key, _, name in rows:
            candidate = reviewed.get(key, {}).get(name)
            if candidate is not None and candidate.status == "ok":
                images[name] = candidate.path
        failed = _draw_all(images, pictures_dir)
    _remove_outdated(reviewed, failed, pictures_dir)

    def picture(key, name):
        """What a row shows as its picture, as HTML."""
        if name == "n/a":
            return ""
        candidates = reviewed.get(key)
        if candidates is None:
            if not _names_session_image(name, *key):
                why = "not an image of this session"
            elif not pictures:
                why = "skipped (--no-pictures)"
            # os.path: a name too long for the disk is just not there.
            elif os.path.isfile(pictures_dir / _picture_name(name)):
                return _img(name)
            else:
                why = "no picture; run the check for this subject"
        elif name not in candidates:
            why = "not an image of this session"
        elif candidates[name].status == "not_downloaded":
            why = "not downloaded"
        elif candidates[name].status == "unreadable":
            why = "could not be drawn: the file is damaged"
        elif candidates[name].status == "too_coarse":
            why = "voxels too large"
        elif not pictures:
            why = "skipped (--no-pictures)"
        elif name in failed:
            why = f"could not be drawn: {failed[name]}"
        else:
            return _img(name)
        return f"<p>{escape(why)}</p>"

    figures = {}
    for key, row, name in rows:
        figures.setdefault(key, []).append(_figure(row, picture(key, name)))
    sessions = []
    for (label, session), boxes in figures.items():
        heading = f"sub-{label}" + (f" ses-{session}" if session else "")
        sessions.append(f'<h2>{escape(heading)}</h2>\n<div class="images">\n'
                        + "\n".join(boxes) + "\n</div>")

    page = _PAGE.format(sessions="\n".join(sessions))
    index = out_dir / "index.html"
    # A file name that is not valid text must not stop the page.
    _write(index, lambda path: path.write_bytes(page.encode("utf-8", "replace")))
    return index
