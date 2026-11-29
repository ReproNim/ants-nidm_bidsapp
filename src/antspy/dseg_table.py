"""BIDS ``_dseg.tsv`` lookup table for a discrete segmentation.

The segmentation is an integer image and the two ``--method`` choices number
the same integers differently (see ``label_vocabulary.py``), so the image alone
does not say what a label means. This module writes the BIDS label table
(``index`` and ``name`` columns) next to ``*_dseg.nii.gz``.

Names come from ``ants_seg_to_nidm.antsutils``, the same functions the NIDM
converter calls with the same protocol, so the table and ``nidm.ttl`` cannot
name a label differently. There is no copy of the name tables here.

A label that the protocol does not accept or name is an error, never a blank
or a fallback name: naming an id with the other protocol's table gives a
well-formed table that is wrong, which is worse than no table. A refusal leaves
any existing table untouched; the code that writes a new dseg deletes the table
of the old one (see ``ANTsSegmentation._organize_bids_output``).
"""
import csv
import os
from pathlib import Path

import numpy as np

#: Which label protocol each --method's segmentation is numbered in.
#:
#: These are not interchangeable and the difference is invisible downstream.
#: ``fusion`` votes over the OASIS-TRT-20 DKT31_CMA atlases, whose subcortical
#: ids follow the Neuromorphometrics/BrainCOLOR protocol; ``quick`` warps a
#: template map numbered in FreeSurfer aseg ids. Both occupy the same numeric
#: range, so naming one with the other's table yields a valid NIDM file full of
#: wrong structures -- see src/antspy/label_vocabulary.py.
LABEL_PROTOCOL_BY_METHOD = {
    "fusion": "neuromorphometrics",
    "quick": "freesurfer",
}

BACKGROUND_NAME = "Background"
COLUMNS = ("index", "name")


def dseg_tsv_path(dseg_path):
    """``..._dseg.nii.gz`` -> ``..._dseg.tsv``, same directory and entities."""
    name = Path(dseg_path).name
    if not name.endswith("_dseg.nii.gz"):
        raise ValueError(f"not a dseg image name: {name}")
    return Path(dseg_path).with_name(name[: -len(".nii.gz")] + ".tsv")


def label_ids_in_image(dseg_path):
    """Sorted distinct integer values of the segmentation, background included."""
    # Imported here: tests/test_run.py replaces nibabel in sys.modules at
    # collection time, and a module-level binding would keep the mock.
    import nibabel as nib

    data = np.asanyarray(nib.load(str(dseg_path)).dataobj)
    ids = np.unique(data)
    as_int = ids.astype(np.int64)
    if not np.array_equal(as_int, ids):
        raise ValueError(f"{dseg_path} holds non-integer label values")
    return [int(i) for i in as_int]


def label_names(ids, protocol):
    """``{id: name}`` for the non-background ``ids`` under ``protocol``.

    Raises ValueError for an id the protocol does not accept or name. The
    acceptance check is the converter's own (an id with a name in one
    protocol's table can still belong to the other protocol's vocabulary).
    """
    from ants_seg_to_nidm import antsutils

    accepted_by = {
        antsutils.NEUROMORPHOMETRICS: antsutils.neuromorphometrics_ids(),
        antsutils.FREESURFER: antsutils.FREESURFER_IDS,
    }
    if protocol not in accepted_by:
        raise ValueError(f"unknown label protocol {protocol!r}")
    ids = {int(i) for i in ids}
    foreign = sorted(ids - accepted_by[protocol])
    names = {i: antsutils.get_id_to_struct(i, protocol=protocol)
             for i in sorted(ids - set(foreign))}
    unnamed = sorted(i for i, n in names.items() if n is None)
    bad = foreign + unnamed
    if bad:
        groups = {}
        for i in bad:
            others = tuple(sorted(p for p, accepted in accepted_by.items()
                                  if p != protocol and i in accepted))
            groups.setdefault(others, []).append(i)
        hints = [f"{', '.join(map(str, ids))} (accepted under "
                 + (", ".join(map(repr, others)) if others else "neither protocol") + ")"
                 for others, ids in groups.items()]
        raise ValueError(
            f"label id(s) not accepted under the {protocol!r} label protocol: "
            + "; ".join(hints) + ". Not writing a lookup table that would "
            "leave them unnamed or name them with another protocol."
        )
    return names


def write_dseg_tsv(dseg_path, method):
    """Write the lookup table for ``dseg_path`` and return its path.

    One row per label present in the image, background (0) first. Any table
    already next to the image is replaced only after the new names are
    computed and validated (a refusal leaves it untouched, which matters when
    an existing derivative is re-read with the wrong method), and the new one
    is written to a temporary file and renamed into place. Deleting the table
    of an older image is the caller's job when it writes a new image.
    """
    out = dseg_tsv_path(dseg_path)
    if method not in LABEL_PROTOCOL_BY_METHOD:
        raise ValueError(f"no label protocol registered for method {method!r}")
    protocol = LABEL_PROTOCOL_BY_METHOD[method]
    present = label_ids_in_image(dseg_path)
    names = label_names([i for i in present if i != 0], protocol)
    rows = []
    if 0 in present:
        rows.append((0, BACKGROUND_NAME))
    rows.extend((i, names[i]) for i in present if i != 0)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp, delimiter="\t", lineterminator="\n")
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return out
