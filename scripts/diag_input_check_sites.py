"""Count the sessions --check-inputs would flag, over many datasets.

Runs the review behind --check-inputs on every
<tree>/study-*/site-*/sourcedata/raw. It reads file names and image headers
only and writes nothing into the tree.

<out.tsv> gets one line per flagged session, with its default image, voxel
size and extent. The counts per site and flag go to the screen, with the
subjects and sessions that have no anat folder, and those that have one but no
image of the suffix.

Usage: python scripts/diag_input_check_sites.py <tree> <out.tsv> [--study NAME]
Run it inside the app container, or anywhere with nibabel, pybids and natsort.
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.antspy.input_review import FLAGS, review_dataset  # noqa: E402

COLUMNS = ("study", "site", "subject", "session", "flags", "images", "default",
           "voxel_size_mm", "extent_mm", "status")


def _numbers(values):
    return "x".join(f"{v:g}" for v in values) if values else "n/a"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tree", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--study", default="study-*", help="folder name or pattern")
    args = parser.parse_args()

    sites = sorted(args.tree.glob(f"{args.study}/site-*/sourcedata/raw"))
    if not sites:
        sys.exit(f"no {args.study}/site-*/sourcedata/raw in {args.tree}")

    totals = Counter()
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(COLUMNS)
        for raw in sites:
            site, study = raw.parents[1].name, raw.parents[2].name
            reviews, without_anat = review_dataset(raw)
            counts = Counter(flag for r in reviews for flag in r.flags)
            no_image = [r for r in reviews if not r.candidates]
            missing = sum(any(c.status == "not_downloaded" for c in r.candidates)
                          for r in reviews)
            totals += counts + Counter(sites=1, sessions=len(reviews))
            for r in reviews:
                if not r.flags:
                    continue
                shown = next((c for c in r.candidates if c.path == r.default),
                             r.candidates[0] if r.candidates else None)
                writer.writerow([
                    study, site, r.subject, r.session or "n/a", ",".join(r.flags),
                    len(r.candidates), r.default.name if r.default else "n/a",
                    _numbers(shown and shown.voxel_size),
                    _numbers(shown and shown.extent),
                    shown.status if shown else "n/a"])
            f.flush()
            print(f"{study} {site}: {len(reviews)} sessions, "
                  + (", ".join(f"{counts[k]} {k}" for k in FLAGS if counts[k])
                     or "nothing flagged")
                  + (f"; {missing} with images not downloaded" if missing else "")
                  + (f"; no anat folder: {', '.join(without_anat)}"
                     if without_anat else "")
                  + (f"; anat folder without a T1w: {len(no_image)}"
                     if no_image else ""), flush=True)
    print("TOTAL " + ", ".join(f"{totals[k]} {k}"
                               for k in ("sites", "sessions", *FLAGS)))


if __name__ == "__main__":
    main()
