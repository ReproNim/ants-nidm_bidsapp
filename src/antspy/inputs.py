"""Choice of the anatomical image to segment.

A BIDS subject or session can hold several images of the requested suffix:
ABIDE II's longitudinal sites name every file ``run-1``, and UCLA_Long adds an
``acq-hires`` acquisition beside the standard one. Exactly one image is
segmented per subject/session, chosen by:

1. no ``acq-`` entity before any ``acq-`` entity (the site's standard
   acquisition over its variants),
2. then no other optional entities (``ce-``, ``rec-``, ...) before some,
3. then the lowest ``run-`` number (a file with no run counts as run 0),
4. then the file name.

Images coarser than ``max_voxel_size`` in any dimension are skipped and the
next one in that order is used; if none is fine enough, nothing is chosen and
the subject fails. ABIDE II UCLA_Long's ``acq-hires`` T1w, for example, is
1.5 x 1.5 x 4 mm, too coarse for a cortical parcellation. A damaged image
(downloaded, but its header cannot be read) ranks after every readable one, so
it is used only when nothing else is left (and then fails when loaded).

An image that is not downloaded (a link with no target, or an unlocked
git-annex pointer) is different: it keeps its place in the order. If it ranks
above every other usable image it is the choice, and the subject fails with the
command to fetch it, instead of the next image being segmented in its place.

Every caller that needs the input path uses this, so segmentation and the
recorded provenance name the same file. The choice and every skipped
alternative are logged.
"""
import re
import shlex
from collections import namedtuple
from itertools import takewhile
from pathlib import Path

DEFAULT_MAX_VOXEL_SIZE = 2.0  # mm, any dimension

# A git-annex pointer is a small text file that holds the object's key.
_ANNEX_POINTER_START = b"/annex/objects/"
_ANNEX_POINTER_MAX_BYTES = 32 * 1024

# chosen: Path or None; not_used: Paths ranked below the choice that are not too
# coarse (they may be damaged or not downloaded); too_coarse: (Path, voxel size
# tuple) pairs over the limit; unreadable: damaged Paths; not_downloaded: every
# Path that is not downloaded, best first.
AnatChoice = namedtuple(
    "AnatChoice", ["chosen", "not_used", "too_coarse", "unreadable", "not_downloaded"],
    defaults=((), ()))


def rank_key(entry):
    """Sort key of one ``(path, entities)`` entry, smallest first.

    The first two values are the preferences on entities (no ``acq-``, then no
    other optional entity). Images equal in both are separated only by the run
    number and the file name.
    """
    path, entities = entry
    others = set(entities) - {"acq", "run"}
    run = entities.get("run", "0")
    return ("acq" in entities, bool(others),
            int(run) if run.isdigit() else float("inf"), path.name)


def ranked_anat_entries(bids_dir, subject, session=None, suffix="T1w"):
    """``(path, entities)`` of every matching image, best first; [] if none.

    ``subject`` and ``session`` are BIDS labels without their ``sub-``/``ses-``
    prefixes.
    """
    anat_dir = Path(bids_dir) / f"sub-{subject}"
    if session:
        anat_dir = anat_dir / f"ses-{session}"
    anat_dir = anat_dir / "anat"
    if not anat_dir.is_dir():
        return []
    prefix = f"sub-{subject}" + (f"_ses-{session}" if session else "")
    pattern = re.compile(
        rf"^{re.escape(prefix)}((?:_[a-zA-Z0-9]+-[a-zA-Z0-9]+)*)_{re.escape(suffix)}\.nii(\.gz)?$"
    )
    found = []
    for path in anat_dir.iterdir():
        m = pattern.match(path.name)
        if not m:
            continue
        entities = dict(e.split("-", 1) for e in m.group(1).split("_") if e)
        found.append((path, entities))
    return sorted(found, key=rank_key)


def rank_anat_inputs(bids_dir, subject, session=None, suffix="T1w"):
    """The paths of ranked_anat_entries."""
    return [path for path, _ in ranked_anat_entries(bids_dir, subject, session, suffix)]


def is_downloaded(path):
    """False if ``path`` has no content yet: no file, or a git-annex pointer.

    A file that cannot be read counts as downloaded, so it is handled as damaged.
    """
    path = Path(path)
    try:
        if not path.exists():  # follows links
            return False
        if path.is_file() and path.stat().st_size < _ANNEX_POINTER_MAX_BYTES:
            with open(path, "rb") as f:
                return f.read(len(_ANNEX_POINTER_START)) != _ANNEX_POINTER_START
    except OSError:
        pass
    return True


def read_geometry(path):
    """(voxel size, extent) in mm of the first three axes, from the header only."""
    import nibabel as nib
    header = nib.load(str(path)).header
    zooms = [float(z) for z in header.get_zooms()[:3]]
    extent = [z * n for z, n in zip(zooms, header.get_data_shape()[:3])]
    return (tuple(round(z, 3) for z in zooms),
            tuple(round(e, 3) for e in extent))


def voxel_size(path):
    """Voxel size in mm of the first three dimensions, from the header only."""
    return read_geometry(path)[0]


def choose_from_ranked(ranked, max_voxel_size=None, downloaded=is_downloaded,
                       voxel_size=voxel_size):
    """The AnatChoice for images already ranked best first.

    ``downloaded`` and ``voxel_size`` take a path, so a caller that has already
    read the files can answer from what it read. ``voxel_size`` raises for a
    damaged image.
    """
    fine, unreadable, too_coarse, not_downloaded = [], [], [], []
    for path in ranked:
        if not downloaded(path):
            not_downloaded.append(path)
        elif max_voxel_size is not None:
            try:
                zooms = voxel_size(path)
            except Exception:
                unreadable.append(path)
                continue
            if max(zooms) > max_voxel_size:
                too_coarse.append((path, zooms))
                continue
        fine.append(path)
    fine += unreadable
    return AnatChoice(fine[0] if fine else None, fine[1:], too_coarse,
                      tuple(unreadable), tuple(not_downloaded))


def log_choice(choice, suffix, max_voxel_size, logger):
    """Log the image chosen and every one that was skipped."""
    if choice.chosen is not None:
        logger.info(f"{suffix} input: {choice.chosen.name}")
    for path in choice.not_used:
        logger.info(f"  not used: {path.name}")
    for path in choice.not_downloaded:
        logger.warning(f"  not downloaded: {path.name}")
    for path in choice.unreadable:
        logger.warning(f"  header unreadable, ranked last: {path.name}")
    for path, zooms in choice.too_coarse:
        logger.warning(f"  not used, voxels {zooms} mm exceed {max_voxel_size} mm: {path.name}")


def choose_anat_input(bids_dir, subject, session=None, suffix="T1w",
                      max_voxel_size=None, logger=None):
    """Pick the image to segment; see the module docstring for the order."""
    ranked = rank_anat_inputs(bids_dir, subject, session, suffix)
    choice = choose_from_ranked(ranked, max_voxel_size)
    if logger is not None:
        log_choice(choice, suffix, max_voxel_size, logger)
    return choice


def select_anat_input(bids_dir, subject, session=None, suffix="T1w", logger=None):
    """Return the best-ranked image for one subject/session, or None."""
    return choose_anat_input(bids_dir, subject, session, suffix, logger=logger).chosen


def bids_relative(path, bids_dir):
    """``path`` relative to the BIDS root as a POSIX string, else its name."""
    if bids_dir is None:
        return Path(path).name
    try:
        return Path(path).relative_to(Path(bids_dir)).as_posix()
    except ValueError:
        return Path(path).name


def missing_downloads(choice):
    """The images to fetch before ``choice`` can be used; [] if it is downloaded.

    Every not-downloaded image ranked above the first downloaded one, so one
    `datalad get` is enough.
    """
    ranked = [choice.chosen, *choice.not_used]
    return list(takewhile(lambda p: p in choice.not_downloaded, ranked))


def missing_download_message(paths, bids_dir):
    """Why the run stops, and how to fetch ``paths``."""
    files = " ".join(shlex.quote(bids_relative(p, bids_dir)) for p in paths)
    return (f"not downloaded: {files}. In the BIDS folder, run `datalad get {files}` "
            "and try again. If the data is downloaded, check that the folder the "
            "links point to is mounted in the container.")


def recorded_anat_input(subject_dir, bids_dir):
    """The input a finished segmentation recorded, as an AnatChoice, or None.

    save_results writes the segmented image into the dseg sidecar as a BIDS
    ``Sources`` entry (``bids:raw:<path relative to the BIDS root>``). Reading
    it back lets a run that skips segmentation name the image that was
    actually segmented, instead of choosing again under the current rule.
    Returns None when there is no sidecar or it has no such entry, which is
    the case for derivatives written before the sidecar existed.
    """
    import json

    anat_dir = Path(subject_dir) / "anat"
    sidecars = sorted(anat_dir.glob("*_dseg.json")) if anat_dir.is_dir() else []
    for sidecar in sidecars:
        try:
            sources = json.loads(sidecar.read_text()).get("Sources", [])
        except (OSError, ValueError, AttributeError):
            continue
        for source in sources:
            if isinstance(source, str) and source.startswith("bids:raw:"):
                return AnatChoice(Path(bids_dir) / source[len("bids:raw:"):], [], [])
    return None
