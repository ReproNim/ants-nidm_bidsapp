"""The BIDS _dseg.tsv lookup table written next to each segmentation.

No ANTs, GPU or container: the segmentations here are tiny NIfTI files built
with nibabel. The name tables are the NIDM converter's, so the agreement test
runs the converter's own ``read_ants_stats`` and compares what it names.
"""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ants_seg_to_nidm.antsutils")

from src.antspy.dseg_table import (  # noqa: E402
    LABEL_PROTOCOL_BY_METHOD,
    dseg_tsv_path,
    label_names,
    write_dseg_tsv,
)


def _make_dseg(path, ids):
    """Write a dseg whose label ``ids[k]`` has ``k + 1`` voxels (distinct counts)."""
    import nibabel as nib

    n = sum(range(1, len(ids) + 1)) + 4
    data = np.zeros((n, 1, 1), dtype=np.int32)
    pos = 1
    for k, lab in enumerate(ids):
        data[pos:pos + k + 1, 0, 0] = lab
        pos += k + 1
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(path))
    return path


def _read_tsv(path):
    lines = Path(path).read_text().splitlines()
    return lines[0].split("\t"), [tuple(l.split("\t")) for l in lines[1:]]


def _names(path):
    return {int(i): n for i, n in _read_tsv(path)[1]}


def test_fusion_uses_neuromorphometrics_names(tmp_path):
    seg = _make_dseg(tmp_path / "sub-01_space-orig_dseg.nii.gz", [47, 48, 35, 1002, 2035])
    names = _names(write_dseg_tsv(seg, "fusion"))
    assert names[47] == "Right-Hippocampus"
    assert names[48] == "Left-Hippocampus"
    assert names[35] == "Brain-Stem"


def test_quick_uses_freesurfer_names(tmp_path):
    seg = _make_dseg(tmp_path / "sub-01_space-orig_dseg.nii.gz", [16, 17, 53, 1002])
    names = _names(write_dseg_tsv(seg, "quick"))
    assert names[16] == "Brain-Stem"
    assert names[17] == "Left-Hippocampus"
    assert names[53] == "Right-Hippocampus"


def test_same_integer_gets_different_names_per_method(tmp_path):
    """47 is the right hippocampus for fusion; in aseg it is another structure."""
    a = _make_dseg(tmp_path / "sub-01_space-orig_dseg.nii.gz", [47])
    b = _make_dseg(tmp_path / "sub-02_space-orig_dseg.nii.gz", [47])
    assert _names(write_dseg_tsv(a, "fusion"))[47] == "Right-Hippocampus"
    assert _names(write_dseg_tsv(b, "quick"))[47] != "Right-Hippocampus"


def test_columns_background_and_present_labels_only(tmp_path):
    seg = _make_dseg(tmp_path / "sub-01_space-orig_dseg.nii.gz", [35, 47])
    header, rows = _read_tsv(write_dseg_tsv(seg, "fusion"))
    assert header == ["index", "name"]
    assert rows == [("0", "Background"), ("35", "Brain-Stem"), ("47", "Right-Hippocampus")]


def test_no_background_row_when_image_has_none(tmp_path):
    import nibabel as nib

    seg = tmp_path / "sub-01_space-orig_dseg.nii.gz"
    nib.save(nib.Nifti1Image(np.full((2, 2, 2), 35, dtype=np.int32), np.eye(4)), str(seg))
    assert _read_tsv(write_dseg_tsv(seg, "fusion"))[1] == [("35", "Brain-Stem")]


@pytest.mark.parametrize("method,bad", [("fusion", 17), ("quick", 59), ("fusion", 9999)])
def test_id_without_a_name_in_the_protocol_fails(tmp_path, method, bad):
    """17 is aseg's left hippocampus and 59 is Neuromorphometrics' right
    thalamus; each has a name in the other protocol's table, which is exactly
    the silent wrong name. No table is written."""
    seg = _make_dseg(tmp_path / "sub-01_space-orig_dseg.nii.gz", [bad])
    with pytest.raises(ValueError, match=str(bad)):
        write_dseg_tsv(seg, method)
    assert not dseg_tsv_path(seg).exists()


def test_unknown_method_fails(tmp_path):
    seg = _make_dseg(tmp_path / "sub-01_space-orig_dseg.nii.gz", [35])
    with pytest.raises(ValueError):
        write_dseg_tsv(seg, "atropos")


@pytest.mark.parametrize("stem", [
    "sub-01_space-orig_dseg",
    "sub-01_ses-baseline_space-orig_dseg",
])
def test_file_name_matches_the_dseg_entities(tmp_path, stem):
    seg = _make_dseg(tmp_path / f"{stem}.nii.gz", [35])
    assert write_dseg_tsv(seg, "fusion") == tmp_path / f"{stem}.tsv"
    assert sorted(p.name for p in tmp_path.glob("*.tsv")) == [f"{stem}.tsv"]


@pytest.mark.parametrize("method", sorted(LABEL_PROTOCOL_BY_METHOD))
def test_table_agrees_with_the_nidm_converter(tmp_path, method):
    """The converter names each label from the same antsutils functions; run its
    read_ants_stats on the same labels and compare structure names."""
    import pandas as pd
    from ants_seg_to_nidm import antsutils

    protocol = LABEL_PROTOCOL_BY_METHOD[method]
    ids = sorted(antsutils.neuromorphometrics_ids() if protocol == "neuromorphometrics"
                 else antsutils.FREESURFER_IDS)
    # Only ids that ants-cdes.json already has a Volume element for, as for real runs.
    cdes = json.loads(Path(antsutils.cde_file).read_text())
    have = {k.split("hemi")[0].rstrip(", ") for k in cdes if "measure='Volume'" in k}
    ids = [i for i in ids
           if f"ANTSDKT(structure='{antsutils.get_id_to_struct(i, protocol)}'" in have]
    seg = _make_dseg(tmp_path / "sub-01_space-orig_dseg.nii.gz", ids)
    table = _names(write_dseg_tsv(seg, method))

    stats = tmp_path / "labelstats.csv"
    pd.DataFrame({"Label": ids, "VolumeInVoxels": range(1, len(ids) + 1),
                  "Volume_mm3": range(1, len(ids) + 1)}).to_csv(stats, index=False)
    vols = tmp_path / "brainvols.csv"
    pd.DataFrame({"BVOL": [1.0], "LABELVOL": [1.0]}).to_csv(vols, index=False)
    measures = antsutils.read_ants_stats(str(stats), str(vols), str(seg),
                                         force_error=False, label_protocol=protocol)

    label_by_cde = {v["id"]: v["label"] for v in cdes.values() if isinstance(v, dict)}
    by_count = {}
    for cde_id, value in measures:
        label = label_by_cde[cde_id]
        if label.endswith(" Volume (mm^3)") and not label.startswith(("BVOL", "LABELVOL")):
            by_count[int(float(value))] = label[: -len(" Volume (mm^3)")]
    assert len(by_count) == len(ids) and len(ids) > 20
    for k, lab in enumerate(ids, start=1):
        assert by_count[k] == table[lab], (lab, by_count[k], table[lab])


def test_file_format_is_lf_utf8_with_trailing_newline(tmp_path):
    seg = _make_dseg(tmp_path / "sub-01_space-orig_dseg.nii.gz", [35, 47])
    raw = write_dseg_tsv(seg, "fusion").read_bytes()
    assert b"\r" not in raw
    assert raw.endswith(b"Right-Hippocampus\n")
    raw.decode("utf-8")


def test_non_integer_labels_are_refused(tmp_path):
    import nibabel as nib

    seg = tmp_path / "sub-01_space-orig_dseg.nii.gz"
    nib.save(nib.Nifti1Image(np.full((2, 2, 2), 35.5, dtype=np.float32), np.eye(4)), str(seg))
    with pytest.raises(ValueError, match="non-integer"):
        write_dseg_tsv(seg, "fusion")
    assert not dseg_tsv_path(seg).exists()


def test_refused_rerun_keeps_the_existing_table_byte_identical(tmp_path):
    """--skip-ants with the wrong --method must not destroy the correct table."""
    seg = _make_dseg(tmp_path / "sub-01_space-orig_dseg.nii.gz", [35, 47])
    table = write_dseg_tsv(seg, "fusion")
    before = table.read_bytes()
    with pytest.raises(ValueError):
        write_dseg_tsv(seg, "quick")
    assert table.read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []


def test_refusal_names_the_protocol_that_accepts_the_id(tmp_path):
    seg = _make_dseg(tmp_path / "sub-01_space-orig_dseg.nii.gz", [17])
    with pytest.raises(ValueError) as err:
        write_dseg_tsv(seg, "fusion")
    text = str(err.value)
    assert "not accepted under the 'neuromorphometrics'" in text
    assert "17 (accepted under 'freesurfer')" in text


def test_refusal_message_has_one_clause_per_protocol(tmp_path):
    seg = _make_dseg(tmp_path / "sub-01_space-orig_dseg.nii.gz", [16, 17, 53, 9999])
    with pytest.raises(ValueError) as err:
        write_dseg_tsv(seg, "fusion")
    text = str(err.value)
    assert text.count("accepted under 'freesurfer'") == 1
    assert "(accepted under neither protocol)" in text


def test_label_names_rejects_unknown_protocol():
    # 16 is accepted by the FreeSurfer protocol, so only the protocol check can refuse it.
    with pytest.raises(ValueError, match="unknown label protocol"):
        label_names([16], "mni")
