"""Which sessions have an unclear choice of anatomical image.

The check command and the jobs both use this, so they see the same default and
the same flags. The default is the image inputs.choose_anat_input picks; the
flags say why a person might want to pick another one.
"""
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from natsort import natsorted

from .inputs import (
    DEFAULT_MAX_VOXEL_SIZE, AnatChoice, choose_from_ranked, is_downloaded,
    rank_key, ranked_anat_entries, read_geometry)

FLAGS = ("several_runs", "several_variants", "contrast", "odd_dimensions",
         "unreadable", "no_usable_image", "only_acq")
# Flags that need a decision from the user.
BLOCKING = tuple(f for f in FLAGS if f != "only_acq")

# An image outside these limits on any axis does not look like a whole head.
MIN_EXTENT_MM = 100.0
MAX_EXTENT_MM = 400.0

# A missing download is expected to be usable once fetched.
_USABLE = ("ok", "not_downloaded")
_THREADS = 8


@dataclass(frozen=True)
class Candidate:
    """One image of a session. voxel_size and extent are None if unknown."""
    path: Path
    status: str  # "ok", "too_coarse", "unreadable" or "not_downloaded"
    voxel_size: Optional[tuple] = None  # mm
    extent: Optional[tuple] = None  # mm


@dataclass(frozen=True)
class SessionReview:
    subject: str  # label without "sub-"
    session: Optional[str]  # label without "ses-"; None if there is no session folder
    candidates: tuple  # Candidate, best first
    default: Optional[Path]
    tied: tuple  # usable Paths ranked equal to the default, including it
    flags: tuple  # codes, in the order of FLAGS
    choice: Optional[AnatChoice] = None  # choose_anat_input's result

    @property
    def needs_decision(self):
        return any(flag in BLOCKING for flag in self.flags)


def _inspect(path, max_voxel_size):
    if not is_downloaded(path):
        return Candidate(path, "not_downloaded")
    try:
        voxel, extent = read_geometry(path)
    except Exception:
        return Candidate(path, "unreadable")
    too_coarse = max_voxel_size is not None and max(voxel) > max_voxel_size
    return Candidate(path, "too_coarse" if too_coarse else "ok", voxel, extent)


def _tie_flag(tied_entities):
    """The flag for images that only the run number or the file name separates."""
    others = [{k: v for k, v in e.items() if k != "run"} for e in tied_entities]
    runs = [e.get("run", "0") for e in tied_entities]
    only_runs_differ = (
        all(o == others[0] for o in others)
        and all(r.isdigit() for r in runs)
        and len({int(r) for r in runs}) == len(runs))
    return "several_runs" if only_runs_differ else "several_variants"


def _odd_dimensions(candidate):
    if candidate.extent is None:
        return False
    return (len(candidate.extent) < 3
            or not all(MIN_EXTENT_MM <= e <= MAX_EXTENT_MM for e in candidate.extent))


def review_session(bids_dir, subject, session=None, suffix="T1w",
                   max_voxel_size=DEFAULT_MAX_VOXEL_SIZE):
    """Review the images of one subject or session.

    ``subject`` and ``session`` are BIDS labels without their ``sub-``/``ses-``
    prefixes.
    """
    entries = ranked_anat_entries(bids_dir, subject, session, suffix)
    candidates = {path: _inspect(path, max_voxel_size) for path, _ in entries}

    def voxel_size(path):
        if candidates[path].voxel_size is None:
            raise ValueError(f"unreadable header: {path.name}")
        return candidates[path].voxel_size

    choice = choose_from_ranked(
        list(candidates), max_voxel_size,
        downloaded=lambda path: candidates[path].status != "not_downloaded",
        voxel_size=voxel_size)
    default = choice.chosen

    usable = [(path, entities) for path, entities in entries
              if candidates[path].status in _USABLE]
    entities_of = dict(entries)
    tied = []
    if default is not None and candidates[default].status in _USABLE:
        preference = rank_key((default, entities_of[default]))[:2]
        tied = [(p, e) for p, e in usable if rank_key((p, e))[:2] == preference]

    flags = set()
    if len(tied) > 1:
        flags.add(_tie_flag([entities for _, entities in tied]))
    if default is None:
        flags.add("no_usable_image")
    else:
        if "ce" in entities_of[default]:
            flags.add("contrast")
        if _odd_dimensions(candidates[default]):
            flags.add("odd_dimensions")
    if any(c.status == "unreadable" for c in candidates.values()):
        flags.add("unreadable")
    if len(usable) == 1 and "acq" in usable[0][1]:
        flags.add("only_acq")

    return SessionReview(
        subject, session, tuple(candidates.values()), default,
        tuple(path for path, _ in tied), tuple(f for f in FLAGS if f in flags),
        choice)


def _labelled_folders(parent, prefix):
    """Labels of the ``<prefix>-<label>`` folders in ``parent``."""
    pattern = re.compile(rf"{prefix}-([a-zA-Z0-9]+)")
    matches = (pattern.fullmatch(p.name) for p in Path(parent).iterdir() if p.is_dir())
    return natsorted(m.group(1) for m in matches if m)


def review_dataset(bids_dir, subject=None, suffix="T1w",
                   max_voxel_size=DEFAULT_MAX_VOXEL_SIZE):
    """Review every session of the dataset, or of one subject.

    Returns the reviews in natural order, and the folder names (``sub-01`` or
    ``sub-01_ses-2``) of subjects and sessions that have no ``anat`` folder.
    """
    bids_dir = Path(bids_dir)
    subjects = _labelled_folders(bids_dir, "sub")
    if subject is not None:
        subjects = [s for s in subjects if s == subject]

    to_review, without_anat = [], []
    for label in subjects:
        subject_dir = bids_dir / f"sub-{label}"
        sessions = _labelled_folders(subject_dir, "ses")
        if (subject_dir / "anat").is_dir():
            to_review.append((label, None))
        elif not sessions:
            without_anat.append(f"sub-{label}")
        for session in sessions:
            if (subject_dir / f"ses-{session}" / "anat").is_dir():
                to_review.append((label, session))
            else:
                without_anat.append(f"sub-{label}_ses-{session}")

    # Headers are often on a network disk, where waiting dominates.
    with ThreadPoolExecutor(max_workers=_THREADS) as pool:
        reviews = list(pool.map(
            lambda item: review_session(bids_dir, *item, suffix=suffix,
                                        max_voxel_size=max_voxel_size),
            to_review))
    return reviews, without_anat
