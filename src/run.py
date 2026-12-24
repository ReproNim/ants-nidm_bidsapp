#!/usr/bin/env python3
# src/run.py

import errno
import os
import stat
import sys
import argparse
import json
import logging
from pathlib import Path
import shutil
from datetime import datetime
import shlex
import importlib.metadata
import re
import subprocess
from bids import BIDSLayout
import ants

# Import local modules
from src.antspy.wrapper import ANTsSegmentation
from src.antspy.dseg_table import LABEL_PROTOCOL_BY_METHOD, write_dseg_tsv
from src.antspy.input_check import run_input_check
from src.antspy.input_choices import ChoicesError, read_choices, session_name
from src.antspy.input_review import review_session
from src.antspy.job_input import earlier_outputs, resolve_job_input, warning_text
from src.antspy.inputs import (
    DEFAULT_MAX_VOXEL_SIZE,
    AnatChoice,
    bids_relative,
    choose_anat_input,
    missing_download_message,
    missing_downloads,
    recorded_anat_input,
)

# Version of the BIDS *specification* these derivatives claim conformance to.
# Must never be derived from a library version: pkg_resources.get_distribution
# ('pybids').version returns pybids' package version (0.16.x), which is not a
# valid BIDSVersion value.
BIDS_VERSION = "1.8.0"

# App version. Kept in one place: initialize(), --version, and the per-subject
# processing_summary.json all read it.
APP_VERSION = "0.2.4"

def setup_logger(log_dir, verbose=False):
    """Set up logging configuration."""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_file = os.path.join(log_dir, f"ants-nidm-{timestamp}.log")
    
    # Configure logging
    log_level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger('ants-nidm')

def subject_output_dir(output_dir, bids_subject, bids_session=None):
    """Per-subject output directory -- the unit BABS zips.

    Returns ``<output_dir>/sub-<id>[/ses-<session>]``. Everything produced for a
    subject (segmentation, stats, nidm.ttl, ants_cde.ttl) lives here, so the
    zip's top-level folder is the subject directory and two subjects can never
    write to the same path.

    Args:
        output_dir (str or Path): Derivative root
        bids_subject (str): Subject label without "sub-" prefix
        bids_session (str, optional): Session label without "ses-" prefix
    """
    subject_dir = Path(output_dir) / f"sub-{bids_subject}"
    if bids_session:
        subject_dir = subject_dir / f"ses-{bids_session}"
    return subject_dir


class NIDMInputNotRetrieved(FileNotFoundError):
    """The subject's NIDM input is a symlink with no content behind it.

    That is what a datalad/git-annex clone looks like before ``datalad get``.
    It is not the same as the subject having no NIDM record: treating it as
    a miss would build ``nidm.ttl`` without the inherited demographics and
    provenance and still exit 0, for every subject in the dataset.
    """


def find_nidm_input_file(nidm_input_dir, subject_id, session_id=None, logger=None):
    """Search for NIDM input file in standard locations.

    Candidates are tried most-specific first. The per-subject ``nidm.ttl``
    layout comes first because that is what the shared NIDM datasets use
    (e.g. ``nidm_4.5.0/sub-0051456/nidm.ttl``); the ``sub-<id>.ttl`` and flat
    forms are kept for older/hand-built inputs.

    Args:
        nidm_input_dir (Path): Directory containing NIDM files
        subject_id (str): Subject ID without 'sub-' prefix
        session_id (str, optional): Session ID without 'ses-' prefix
        logger (logging.Logger, optional): if given, a miss in an existing
            input directory is logged as a warning

    Returns:
        Path or None: Path to NIDM file if found, None otherwise

    Raises:
        NIDMInputNotRetrieved: the first candidate present is a dangling
            symlink (annexed content not fetched)
    """
    if nidm_input_dir is None:
        return None

    nidm_input_dir = Path(nidm_input_dir)

    if not nidm_input_dir.exists():
        return None

    subject_dirname = f"sub-{subject_id}"
    candidates = []

    if session_id:
        candidates += [
            nidm_input_dir / subject_dirname / f"ses-{session_id}" / "nidm.ttl",
            nidm_input_dir / f"{subject_dirname}_ses-{session_id}" / "nidm.ttl",
            nidm_input_dir / subject_dirname / f"ses-{session_id}" / f"{subject_dirname}_ses-{session_id}.ttl",
            nidm_input_dir / f"{subject_dirname}_ses-{session_id}.ttl",
        ]

    candidates += [
        nidm_input_dir / subject_dirname / "nidm.ttl",
        nidm_input_dir / subject_dirname / f"{subject_dirname}.ttl",
        nidm_input_dir / f"{subject_dirname}.ttl",
        # Dataset-level fallback: a single NIDM file covering all subjects.
        nidm_input_dir / "nidm.ttl",
    ]

    for c in candidates:
        if c.exists():
            return c
        if c.is_symlink():
            raise NIDMInputNotRetrieved(
                f"NIDM input {c} is a symlink with no content behind it "
                f"(run `datalad get` on the NIDM input dataset)"
            )

    if logger is not None:
        logger.warning(
            f"No NIDM input for sub-{subject_id}"
            + (f" ses-{session_id}" if session_id else "")
            + f" in {nidm_input_dir}; nidm.ttl will not include its"
            " demographics or input provenance"
        )
    return None


# The converter is run in the app's own interpreter by calling its main(),
# not with `python -m ants_seg_to_nidm.ants_seg_to_nidm`: the package
# __init__ imports that module, so -m executed it twice and runpy warned
# (RuntimeWarning, "found in sys.modules ...") on every run.
#
# `python -c` puts the working directory first on sys.path (Python 3.10, the
# image's, has no -P), and Python also reads an empty PYTHONPATH component as
# the working directory. A converter checkout there would then replace the
# installed converter in the conversion. The bootstrap drops every sys.path
# entry that is the working directory before importing; when the working
# directory no longer exists (os.getcwd() raises), it drops only the empty
# entries. This filters the conversion only. The app process, where the NIDM
# input check runs, starts from the console script, so `-c`'s entry never
# reaches it, but an empty PYTHONPATH component does, unfiltered. The
# image's %environment never adds one; a host PYTHONPATH with a leading or
# trailing colon can. Apptainer passes the host's environment through unless
# run with --cleanenv, and BABS does not pass --cleanenv: its run script adds
# only the config's singularity_args, so a BABS job sees the submitting
# shell's PYTHONPATH.
CONVERTER_MODULE = "ants_seg_to_nidm.ants_seg_to_nidm"
CONVERTER_BOOTSTRAP = (
    "import os, sys; "
    'exec("try:\\n cwd = os.getcwd()\\nexcept OSError:\\n cwd = None"); '
    "sys.path[:] = [p for p in sys.path if p and (cwd is None or os.path.abspath(p) != cwd)]; "
    f"from {CONVERTER_MODULE} import main; "
    'sys.argv[0] = "ants_seg_to_nidm"; '
    "sys.exit(main())"
)


def converter_subject_id(bids_subject):
    """The -subjid nidm_conversion passes to ants_seg_to_nidm for a subject label."""
    return f"sub-{bids_subject}"


def nidm_input_subject_problem(nidm_input_file, bids_subject, logger):
    """Run ants_seg_to_nidm's own subject lookup on the input NIDM.

    nidm_conversion later hands this file to the converter with -subjid
    converter_subject_id(bids_subject) and --forcenidm, and the converter
    refuses it when the subject cannot be identified (the file has subjects
    but not this one, or several nodes with its id and not exactly one owning
    an anatomical MRI acquisition). Called before segmenting, so that costs
    seconds rather than a GPU segmentation. The file is only parsed with
    rdflib; a file rdflib cannot parse raises, as it would in the converter.

    Returns:
        str or None: the converter's message when it would refuse the input,
        None when it would find (or, under --forcenidm, add) the subject.
    """
    from contextlib import redirect_stdout
    from io import StringIO

    from rdflib import Graph, util
    from ants_seg_to_nidm.ants_seg_to_nidm import SubjectLookupError, find_subject

    path = str(nidm_input_file)
    graph = Graph()
    graph.parse(path, format=util.guess_format(path))
    printed = StringIO()
    try:
        with redirect_stdout(printed):
            # forceagent=True: nidm_conversion always passes --forcenidm with an input
            find_subject(graph, converter_subject_id(bids_subject), forceagent=True)
    except SubjectLookupError as err:
        return str(err)
    finally:
        for line in printed.getvalue().splitlines():
            if line.strip():
                logger.info(f"NIDM input check: {line.strip()}")
    return None


def fail_on_nidm_input_without_subject(nidm_input_file, bids_subject, log_prefix, logger):
    """Log why the input NIDM cannot take this subject's stats; True if it cannot."""
    problem = nidm_input_subject_problem(nidm_input_file, bids_subject, logger)
    if problem is None:
        return False
    logger.error(f"NIDM input {nidm_input_file} cannot take the stats of {log_prefix}: {problem}")
    logger.error(f"Not segmenting {log_prefix}: fix the NIDM input, or pass --skip-nidm")
    return True


def _ants_version():
    """The ANTsPy (antspyx) version, or None when it cannot be read."""
    try:
        return str(ants.__version__)
    except Exception:
        return None


ANTS_VERSION_LINE = re.compile(r"ANTs Version:\s*v?(\S+)")


def _ants_binary_version():
    """The version of the ANTs binaries (N4, antsBrainExtraction.sh, ...), or None.

    Parsed from the "ANTs Version: x.y.z" line of ``antsRegistration
    --version``, looked up under $ANTSPATH first. No binary, a failing run or
    output without that line gives None: the NIDM then records no ANTs version
    rather than another package's number.
    """
    search = os.pathsep.join(p for p in (os.environ.get("ANTSPATH"), os.environ.get("PATH")) if p)
    exe = shutil.which("antsRegistration", path=search)
    if exe is None:
        return None
    try:
        result = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    match = ANTS_VERSION_LINE.search((result.stdout or "") + "\n" + (result.stderr or ""))
    return match.group(1) if match else None


def _fireants_version():
    """The installed FireANTs version, or None. Read from the package metadata so
    that torch is not imported here (src/registration/fireants.py is the only
    importer of fireants)."""
    try:
        return importlib.metadata.version("fireants")
    except importlib.metadata.PackageNotFoundError:
        return None


def get_version_info(app_version):
    """Version provenance for the delivered outputs.

    Mirrors the sibling freesurfer-nidm app's version_info block so the two
    derivatives can be compared. "ants" is the ANTsPy version (N4 and, under fusion, the joint
    label fusion), "ants-binaries" the ANTs 2.x binaries behind brain extraction
    (antsBrainExtraction.sh), "fireants" the registration engine.
    """
    return {
        "ants-nidm": {
            "version": app_version,
            "source": "setup.py",
            "timestamp": datetime.now().isoformat(),
        },
        "ants": {
            "version": _ants_version() or "unknown",
            "source": "antspyx",
        },
        "ants-binaries": {
            "version": _ants_binary_version() or "unknown",
            "source": "antsRegistration --version",
        },
        "fireants": {
            "version": _fireants_version() or "unknown",
            "source": "fireants",
        },
        "python": {
            "version": sys.version,
            "packages": {},
        },
    }


def read_recorded_version_info(subject_dir):
    """version_info from the subject's existing processing_summary.json, or None."""
    try:
        with open(Path(subject_dir) / "processing_summary.json") as f:
            info = json.load(f).get("version_info")
    except (OSError, ValueError, AttributeError):
        return None
    return info if isinstance(info, dict) else None


def converter_version_options(version_info):
    """The converter's version flags for a version_info block.

    Entries that are missing or "unknown" produce no flag.
    """
    def version_of(key):
        entry = version_info.get(key)
        version = entry.get("version") if isinstance(entry, dict) else None
        return version if isinstance(version, str) and version.strip() and version != "unknown" else None

    options = []
    if version_of("ants-binaries"):
        options += ["--ants-version", version_of("ants-binaries")]
    for key, name in (("ants", "ANTsPy"), ("fireants", "FireANTs"),
                      ("ants-nidm", "ants-nidm_bidsapp")):
        if version_of(key):
            options += ["--software-version", f"{name}={version_of(key)}"]
    return options


def segmentation_version_info(args, subject_dir, app_version):
    """version_info for the software that produced the segmentation being converted.

    A run that segments reports the versions it ran. With --skip-ants the
    segmentation and its stats come from an earlier run, so the current
    versions would be a false claim: the earlier run's recorded version_info
    is used if it exists, and nothing otherwise (``{}``).
    """
    if args.skip_ants:
        return read_recorded_version_info(subject_dir) or {}
    return get_version_info(app_version)


def _failure_reason(segmenter):
    reason = getattr(segmenter, 'last_failure_reason', None)
    return reason if isinstance(reason, str) else None


def resolve_anat_choice(args, segmenter, derivatives_dir, bids_subject, bids_session, logger):
    """The input image to record for this subject/session.

    After segmentation, the segmenter's own choice: choosing again would agree
    only because the rule is deterministic. With --skip-ants, the input the
    existing segmentation recorded in its dseg sidecar, since the current rule
    or --max-voxel-size may pick a different image than the one segmented.
    Only when neither is available is the image chosen afresh.
    Under --skip-ants that fresh choice raises FileNotFoundError when the best
    of several images is not downloaded, since it would be a guess.
    """
    choice = getattr(segmenter, 'last_choice', None)
    if isinstance(choice, AnatChoice):
        return choice
    if args.skip_ants:
        subject_dir = subject_output_dir(derivatives_dir, bids_subject, bids_session)
        choice = recorded_anat_input(subject_dir, args.bids_dir)
        if choice is not None:
            logger.info(f"Input recorded by the existing segmentation: {choice.chosen.name}")
            return choice
        logger.warning(
            "The existing segmentation does not record its input (no Sources in "
            "its dseg sidecar); choosing it again, which may name a different "
            "image than the one segmented")
        choice = choose_anat_input(args.bids_dir, bids_subject, bids_session,
                                   suffix=args.modality, max_voxel_size=args.max_voxel_size)
        missing = missing_downloads(choice)
        # A single image leaves no doubt, and a NIDM-only rerun needs no data.
        if missing and (choice.not_used or choice.too_coarse):
            raise FileNotFoundError(missing_download_message(missing, args.bids_dir))
        return choice
    return choose_anat_input(args.bids_dir, bids_subject, bids_session,
                             suffix=args.modality, max_voxel_size=args.max_voxel_size)


def read_recorded_input_choice(subject_dir, bids_dir, logger):
    """input_choice of the run that made the existing segmentation, or None.

    processing_summary.json may come from a later job that failed or chose
    another image. Its entry counts only if it names the image in the dseg
    sidecar and records no failed or skipped segmentation.
    """
    try:
        with open(Path(subject_dir) / "processing_summary.json") as f:
            summary = json.load(f)
        recorded = summary.get("input_choice")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(recorded, dict):
        return None
    segmented = recorded_anat_input(subject_dir, bids_dir)
    if (segmented is not None
            and summary.get("input_file") == bids_relative(segmented.chosen, bids_dir)
            and not summary.get("failure_reason") and not summary.get("skipped")):
        return recorded
    logger.warning("input_choice was not copied: the earlier "
                   "processing_summary.json does not describe this segmentation")
    return None


def input_choice_entry(job_input):
    """The input_choice entry of processing_summary.json."""
    return {"decided_by": job_input.decided_by, "flags": list(job_input.flags),
            "warnings": list(job_input.warnings)}


def remove_input_warnings(logger, subject_dir):
    """Delete the input_warnings.txt of an earlier run."""
    try:
        (Path(subject_dir) / "input_warnings.txt").unlink(missing_ok=True)
    except OSError as e:
        logger.warning(f"Could not delete the earlier input_warnings.txt: {e}")


def save_input_warnings(logger, subject_dir, label, job_input, bids_dir):
    """Write input_warnings.txt, if the job has warnings, and log it."""
    if not job_input.warnings:
        return
    text = warning_text(label, job_input, bids_dir)
    for line in text.splitlines():
        logger.warning(line)
    try:
        Path(subject_dir).mkdir(parents=True, exist_ok=True)
        (Path(subject_dir) / "input_warnings.txt").write_text(text, encoding="utf-8")
    except OSError as e:
        logger.warning(f"Could not write input_warnings.txt: {e}")


def apply_input_choice(args, derivatives_dir, bids_subject, bids_session, logger):
    """Settle the job's input before anything else is read or written.

    Returns ``(job_input, status)``. A status that is not None ends the job: the
    session is left out in the choices table, or its rows cannot be followed.
    With --skip-ants both are None: the earlier run chose the image.
    """
    if args.skip_ants:
        return None, None
    review = review_session(
        args.bids_dir, bids_subject, bids_session, suffix=args.modality,
        max_voxel_size=args.max_voxel_size)
    table = getattr(args, "input_choices_table", None) or {}
    job_input = resolve_job_input(
        review, table.get((bids_subject, bids_session)), args.bids_dir)
    if not job_input.left_out and job_input.problem is None:
        return job_input, None

    label = session_name(bids_subject, bids_session)
    subject_dir = subject_output_dir(derivatives_dir, bids_subject, bids_session)
    if job_input.left_out:
        outputs = earlier_outputs(subject_dir)
        if outputs:
            logger.error(f"{label} is left out in the choices table, but an earlier "
                         "run left these outputs. Nothing was changed. Remove them, "
                         "or choose an image in the table.")
            for path in outputs:
                logger.error(f"  {path.relative_to(derivatives_dir).as_posix()}")
            return job_input, 1
        logger.info(f"{label} is left out in the choices table; not segmenting it")
        for warning in job_input.warnings:
            logger.warning(f"{label}: {warning}")
    else:
        logger.error(f"Not segmenting {label}: {job_input.problem}")

    remove_input_warnings(logger, subject_dir)
    save_processing_summary(
        logger=logger, subject_dir=subject_dir, bids_subject=bids_subject,
        bids_session=bids_session, app_version=APP_VERSION, succeeded=False,
        nidm_written=False, failure_reason=job_input.problem,
        input_choice=input_choice_entry(job_input), skipped=job_input.left_out)
    return job_input, 0 if job_input.left_out else 1


def finish_job(logger, args, job_input, segmented, derivatives_dir, bids_subject,
               bids_session, **outcome):
    """Write processing_summary.json and, after a segmentation, the warning file.

    ``job_input`` is None with --skip-ants. ``outcome`` is passed on to
    save_processing_summary.
    """
    subject_dir = subject_output_dir(derivatives_dir, bids_subject, bids_session)
    # Read before the summary is replaced: with --skip-ants the earlier run's
    # entry is kept if it fits the segmentation, and its warning file stays.
    input_choice = (input_choice_entry(job_input) if job_input
                    else read_recorded_input_choice(subject_dir, args.bids_dir, logger))
    save_processing_summary(
        logger=logger, subject_dir=subject_dir, bids_subject=bids_subject,
        bids_session=bids_session, app_version=APP_VERSION,
        bids_dir=args.bids_dir, input_choice=input_choice, **outcome)
    # The file says which image was used, so none is written if none was.
    if job_input and segmented:
        save_input_warnings(
            logger, subject_dir, session_name(bids_subject, bids_session),
            job_input, args.bids_dir)


def save_processing_summary(logger, subject_dir, bids_subject, bids_session,
                            app_version, succeeded, nidm_written,
                            bids_dir=None, anat_choice=None, failure_reason=None,
                            version_info=None, input_choice=None, skipped=False):
    """Write processing_summary.json inside the subject directory.

    BABS zips only sub-<id>/, so anything written outside it is dropped from the
    delivered derivative -- which is why this goes in the subject dir and not the
    derivative root. Same file the freesurfer-nidm app ships per subject.

    ``anat_choice`` is choose_anat_input's result: the image segmented, the
    fine-enough images not used, and those skipped as too coarse (with their
    voxel sizes), all relative to ``bids_dir``.

    ``input_choice`` says who decided on the image and what was unclear about
    it. A ``skipped`` session counts as neither success nor failure.
    """
    subject_label = f"sub-{bids_subject}"
    if bids_session:
        subject_label += f"_ses-{bids_session}"

    summary = {
        "total": 1,
        "success": 1 if succeeded else 0,
        "failure": 0 if succeeded or skipped else 1,
        "skipped": 1 if skipped else 0,
        "success_list": [subject_label] if succeeded else [],
        "failure_list": [] if succeeded or skipped else [subject_label],
        "skipped_list": [subject_label] if skipped else [],
        "nidm_written": nidm_written,
        "version_info": (get_version_info(app_version) if version_info is None
                         else version_info),
    }
    if anat_choice is not None:
        if anat_choice.chosen is not None:
            summary["input_file"] = bids_relative(anat_choice.chosen, bids_dir)
        summary["inputs_not_used"] = [bids_relative(p, bids_dir) for p in anat_choice.not_used]
        summary["inputs_too_coarse"] = {
            bids_relative(p, bids_dir): list(z) for p, z in anat_choice.too_coarse}
    if failure_reason:
        summary["failure_reason"] = failure_reason
    if input_choice is not None:
        summary["input_choice"] = input_choice

    try:
        subject_dir = Path(subject_dir)
        subject_dir.mkdir(parents=True, exist_ok=True)
        output_path = subject_dir / "processing_summary.json"
        with open(output_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Processing summary saved to {output_path}")
        return output_path
    except OSError as e:
        # Provenance is not worth failing an otherwise-good subject over.
        logger.warning(f"Could not write processing summary: {e}")
        return None


def create_dataset_description(output_dir, app_version, bids_dir=None):
    """Create a dataset_description.json file in the output directory.

    The dseg sidecars point at the source T1w with BIDS URIs
    (``bids:raw:<path>``), which BIDS only resolves through DatasetLinks, so
    ``bids_dir`` (the input dataset) is recorded as the ``raw`` link, as a
    path relative to the derivative root. Under BABS this file is not part of the
    delivered per-subject zip.
    """
    dataset_description = {
        "Name": "ANTs segmentation derivatives",
        "BIDSVersion": BIDS_VERSION,
        "DatasetType": "derivative",
        "GeneratedBy": [
            {
                "Name": "ANTs BIDS App",
                "Version": app_version,
                "CodeURL": "https://github.com/ReproNim/ants-nidm_bidsapp"
            }
        ],
        "HowToAcknowledge": "Please cite the ANTs segmentation tool and the NIDM standard in your publications."
    }
    
    if bids_dir is not None:
        # Relative to the derivative root, so the file carries no local path.
        raw = os.path.relpath(Path(bids_dir).resolve(), Path(output_dir).resolve())
        dataset_description["DatasetLinks"] = {"raw": Path(raw).as_posix()}

    with open(os.path.join(output_dir, 'dataset_description.json'), 'w') as f:
        json.dump(dataset_description, f, indent=4)


def write_label_table_for_existing_dseg(logger, derivatives_dir, bids_subject,
                                        bids_session, method):
    """Write the ``_dseg.tsv`` for a segmentation made by an earlier run.

    ``--skip-ants`` re-converts existing derivatives with a known ``--method``,
    so a derivative made before the lookup table existed gets its table here,
    from the same protocol rule as a fresh run. The table cannot be written
    when the image holds an id the method's table does not name; a missing dseg
    is logged and left to the NIDM step, which needs it.

    Returns None when nothing went wrong, or the message naming the cause when
    the table was refused (the caller records it as the run's failure reason).
    """
    subject_dir = subject_output_dir(derivatives_dir, bids_subject, bids_session)
    base = f"sub-{bids_subject}" + (f"_ses-{bids_session}" if bids_session else "")
    seg_path = subject_dir / "anat" / f"{base}_space-orig_dseg.nii.gz"
    if not seg_path.exists():
        logger.warning(f"No segmentation at {seg_path}; no label lookup table written")
        return None
    try:
        table = write_dseg_tsv(seg_path, method)
    except Exception as e:
        message = f"Could not write the label lookup table for {seg_path.name}: {e}"
        logger.error(message)
        return message
    logger.info(f"Label lookup table written: {table}")
    return None

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='ANTs Segmentation BIDS App with NIDM outputs')
    
    # Required arguments
    parser.add_argument('bids_dir', help='The directory with the input dataset formatted according to the BIDS standard.')
    parser.add_argument('output_dir', help='The directory where the output files should be stored.')
    parser.add_argument('analysis_level', help='Level of the analysis that will be performed.',
                        choices=['participant', 'session'])
    
    # Optional arguments
    parser.add_argument('--participant-label', '--participant_label', dest='participant_label',
                        help='The label of the participant that should be analyzed. The label corresponds to sub-<participant_label> from the BIDS spec (with or without "sub-" prefix).')
    parser.add_argument('--session-label', '--session_label', dest='session_label',
                        help='The label of the session that should be analyzed. The label corresponds to ses-<session_label> from the BIDS spec (with or without "ses-" prefix).')
    parser.add_argument('--modality', help='Modality to process [default: T1w]',
                        default='T1w')
    
    # Segmentation method
    parser.add_argument('--method', help='Segmentation method to use [default: fusion]. '
                        'With --skip-ants, required: the method that produced --ants-input',
                        choices=['quick', 'fusion'], default=None)
    
    parser.add_argument('--skip-bids-validation', help='Skip BIDS validation step',
                        action='store_true')
    parser.add_argument('--skip-nidm', help='Skip NIDM conversion step',
                        action='store_true')
    
    # Skip ANTs and process existing results
    parser.add_argument('--skip-ants', help='Skip ANTs segmentation and only run NIDM conversion. Requires --ants-input.',
                        action='store_true')
    parser.add_argument('--ants-input', help='Path to existing ANTs segmentation derivatives. Required if --skip-ants is set.',
                        type=str, default=None)
    parser.add_argument('--nidm-input-dir', help='Directory containing existing NIDM files. A session run first tries sub-{id}/ses-{session}/nidm.ttl, sub-{id}_ses-{session}/nidm.ttl, sub-{id}/ses-{session}/sub-{id}_ses-{session}.ttl and sub-{id}_ses-{session}.ttl; every run then tries sub-{id}/nidm.ttl, sub-{id}/sub-{id}.ttl, sub-{id}.ttl and a dataset-level nidm.ttl. If given, it must be an existing, non-empty directory with search permission. Defaults to <bids_dir>/../NIDM for BABS workflows (which may be absent).',
                        type=str, default=None)
    
    parser.add_argument('--num-threads', help='Number of threads to use for processing [default: 1]',
                        type=int, default=1)

    # Registration runs on FireANTs (GPU). --device cuda with no visible GPU
    # fails before any processing rather than falling back: FireANTs on CPU is
    # slower than the ANTs code it replaced, so a silent fallback under a BABS
    # array yields hundreds of many-hour jobs that all exit 0.
    parser.add_argument('--device', help='Compute device for registration [default: cuda]',
                        choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--fireants-batch-size', dest='fireants_batch_size',
                        help='Atlases registered per batch under --method fusion; 0 registers '
                             'all at once [default: 5]. All twenty at once needs more than 80 GB '
                             'of GPU memory (tier-2 OOM on an A100 80GB, 2026-09-07), so the '
                             'default is sized to fit a 40 GB card',
                        type=int, default=5)
    # Without built fused_ops, or on CPU, genericlabel degrades to a one-hot
    # return that warp_atlases argmaxes; see fireants/io/image.py:145-147.
    parser.add_argument('--label-interpolation', dest='label_interpolation',
                        help='Atlas label warping method [default: genericlabel]',
                        choices=['genericlabel', 'nearest'], default='genericlabel')
    parser.add_argument('--max-voxel-size', dest='max_voxel_size', type=float,
                        default=DEFAULT_MAX_VOXEL_SIZE,
                        help='Skip input images with any voxel dimension above this, in mm; '
                             'fail the subject if none is fine enough '
                             f'[default: {DEFAULT_MAX_VOXEL_SIZE}]')

    parser.add_argument('--input-choices', metavar='FILE',
                        help='The input_choices.tsv written by --check-inputs. A job '
                             'segments the image it marks for the session, skips a '
                             'session it leaves out, and stops if the rows of the '
                             'session are unfinished or wrong. Without it, or without '
                             'rows for the session, the default image is used')
    parser.add_argument('--check-inputs', action='store_true',
                        help='Only look for sessions where the choice of input image is '
                             'unclear, then stop. Writes input_choices.tsv, index.html and '
                             'summary.txt to <output_dir>/input_check/. Needs no GPU. Exit '
                             'status: 0 nothing to decide, 3 some sessions need a '
                             'decision, 1 error')
    parser.add_argument('--accept-default-inputs', action='store_true',
                        help='With --check-inputs: accept the default image for every '
                             'session you have not decided on that has one. The table '
                             'records this as bulk')
    parser.add_argument('--no-pictures', action='store_true',
                        help='With --check-inputs: do not draw the pictures for index.html')

    parser.add_argument('-v', '--verbose', help='Verbose output',
                        action='store_true')
    parser.add_argument('--version', action='version',
                        version=f'ANTs BIDS App v{APP_VERSION}')

    args = parser.parse_args()

    # Validate arguments
    # An empty or blank positional is an unset variable in a wrapper script. Path("")
    # is the current directory, so the run would read the directory the job
    # started in as the dataset, or write its logs there.
    for name in ("bids_dir", "output_dir"):
        if not getattr(args, name).strip():
            parser.error(f"{name} must not be empty")
    for name in ("accept_default_inputs", "no_pictures"):
        if getattr(args, name) and not args.check_inputs:
            parser.error(f"--{name.replace('_', '-')} needs --check-inputs")
    if args.check_inputs:
        if args.skip_ants:
            parser.error("--check-inputs cannot be used with --skip-ants")
        if args.session_label is not None:
            parser.error("--check-inputs cannot be used with --session-label: it "
                         "checks every session")
    args.input_choices_table = None
    if args.input_choices is not None:
        if args.check_inputs:
            parser.error("--input-choices cannot be used with --check-inputs, which "
                         "reads the table in <output_dir>/input_check/")
        if args.skip_ants:
            parser.error("--input-choices cannot be used with --skip-ants: the "
                         "earlier run chose the image")
        try:
            args.input_choices_table = read_choices(args.input_choices)
        except (OSError, ChoicesError) as e:
            parser.error(f"--input-choices {args.input_choices!r}: {e}")
    if args.skip_ants and not args.ants_input:
        parser.error("--skip-ants requires --ants-input to specify existing ANTs derivatives")
    if args.method is None:
        # The two methods number structures differently (LABEL_PROTOCOL_BY_METHOD),
        # and nothing in existing derivatives records which one made them.
        if args.skip_ants:
            parser.error("--skip-ants requires --method: the method that produced "
                         "--ants-input decides how its label ids are named")
        args.method = 'fusion'
    if args.fireants_batch_size < 0:
        parser.error("--fireants-batch-size must be >= 0 (0 means all atlases at once)")
    # An explicit --nidm-input-dir that is not there is a typo or a missing
    # mount, not a subject without NIDM: fail before any processing instead
    # of building NIDM without the input. The default (<bids_dir>/../NIDM,
    # what BABS relies on) may still be absent.
    # An empty value (an unset variable in a wrapper) would otherwise mean
    # the current directory, which can hold a previous run's output.
    # The lookup only stats fixed candidate paths and never lists the
    # directory, so search permission is all it needs.
    if args.nidm_input_dir is not None:
        value = args.nidm_input_dir
        if not value.strip():
            parser.error("--nidm-input-dir must not be empty")
        nidm_dir = Path(value)
        # os.stat, not Path.is_dir(): from Python 3.14 is_dir() returns False
        # on EACCES, which would report an inaccessible directory as missing.
        try:
            is_dir = stat.S_ISDIR(os.stat(nidm_dir).st_mode)
        except (FileNotFoundError, NotADirectoryError):
            is_dir = False
        except OSError as e:
            if e.errno == errno.ELOOP:
                is_dir = False
            else:
                # e.g. a parent directory without search permission
                parser.error(f"--nidm-input-dir {value!r} cannot be accessed: {e.strerror}")
        if not is_dir:
            parser.error(f"--nidm-input-dir {value!r} is not a directory "
                         "(when running in a container, check that it is mounted)")
        if not os.access(nidm_dir, os.X_OK):
            parser.error(f"--nidm-input-dir {value!r} is not searchable")
        # A directory with no entries at all holds no input for any subject:
        # usually an uninstalled datalad subdataset or an empty mount. Without
        # read permission it cannot be listed; the lookup does not need to.
        try:
            with os.scandir(nidm_dir) as entries:
                is_empty = next(entries, None) is None
        except PermissionError:
            is_empty = False
        except OSError as e:
            parser.error(f"--nidm-input-dir {value!r} cannot be accessed: {e.strerror}")
        if is_empty:
            parser.error(f"--nidm-input-dir {value!r} is empty (if it is a datalad "
                         "subdataset that was never installed, 'datalad get -n' "
                         "installs it and 'datalad get' fetches the NIDM files; when "
                         "running in a container, check that the right directory is "
                         "mounted)")

    return args

def initialize(args):
    """Initialize the ANTs BIDS app.
    Args:
        args: Command line arguments
    Returns:
        tuple: (layout, segmenter, derivatives_dir, nidm_input_dir)
    """
    # Normalize incoming paths from argparse to Path objects
    args.bids_dir = Path(args.bids_dir)
    args.output_dir = Path(args.output_dir)

    # Initialize BIDS Layout
    layout = BIDSLayout(str(args.bids_dir), validate=not args.skip_bids_validation)

    # Handle NIDM input directory
    # Use CLI argument if provided, otherwise default to BABS location
    if args.nidm_input_dir is None:
        nidm_input_dir = args.bids_dir.parent / "NIDM"
    else:
        nidm_input_dir = Path(args.nidm_input_dir)

    # parse_arguments() already rejected a missing explicit --nidm-input-dir;
    # only the default location can be absent here.
    if not nidm_input_dir.exists():
        nidm_input_dir = None

    # Per-subject output layout (study-wide standard): everything this app
    # produces for a subject lives under <output_dir>/sub-<id>/, so the BABS
    # zip's top-level folder is the subject directory and results land as
    # <derivative_name>/sub-<id>/... when unzipped. There is deliberately no
    # app-name wrapper directory and no shared nidm/ directory: a shared
    # nidm/nidm.ttl made every subject's NIDM collide on one path, and
    # `unzip -n` at merge time silently kept only the first subject's copy.
    derivatives_dir = args.output_dir
    derivatives_dir.mkdir(parents=True, exist_ok=True)

    # dataset_description.json describes the derivative root, which is owned by
    # the surrounding dataset (BABS/DataLad) rather than by a per-subject job.
    # It is written for standalone runs; under BABS only sub-<id>/ is zipped, so
    # this file is not part of the delivered per-subject unit and cannot collide.
    create_dataset_description(derivatives_dir, APP_VERSION, bids_dir=args.bids_dir)

    # Initialize segmentation with appropriate parameters (only if not skipping ANTs)
    segmenter = None
    if not args.skip_ants:
        segmenter = ANTsSegmentation(
            bids_dir=str(args.bids_dir),
            output_dir=str(derivatives_dir),
            modality=args.modality,
            num_threads=args.num_threads,
            verbose=args.verbose,
            device=args.device,
            fireants_batch_size=args.fireants_batch_size,
            label_interpolation=args.label_interpolation,
            max_voxel_size=args.max_voxel_size,
        )

    return layout, segmenter, derivatives_dir, nidm_input_dir

def nidm_conversion(logger, derivatives_dir, bids_subject, nidm_input_file=None,
                    bids_session=None, verbose=False, input_file=None,
                    method=None, version_info=None):
    """Convert ANTs segmentation outputs to NIDM format.

    Writes ``nidm.ttl`` (and the shared ``ants_cde.ttl`` vocabulary, which
    ants_seg_to_nidm serializes next to the -o target) into the subject's own
    output directory, alongside the segmentation results. The output is always
    named ``nidm.ttl`` -- subject identity is carried by the directory, which is
    also what keeps concurrent subjects from colliding.

    Args:
        logger: Logger instance
        derivatives_dir (str or Path): Derivative root (output_dir)
        bids_subject (str): Subject label (without "sub-" prefix)
        nidm_input_file (Path or None): Optional existing NIDM TTL file to append to
        bids_session (str): Session label (without "ses-" prefix)
        verbose (bool): Enable verbose output
        input_file (str or Path): Path to the input T1w file
        method (str or None): Segmentation method that produced the stats, used
            to pick the label protocol the converter names structures with. An
            unrecognised or absent method falls back to FreeSurfer, which is
            what every caller got before the protocol existed.
        version_info (dict or None): version_info of the software that produced
            the segmentation (see get_version_info), recorded in the NIDM. None
            means this run's own versions; ``{}`` records none.
    Returns:
        bool: True if conversion succeeded, False otherwise
    """
    log_prefix = f"subject {bids_subject}" + (f", session {bids_session}" if bids_session else "")

    try:
        derivatives_dir = Path(derivatives_dir)
        subject_dir = subject_output_dir(derivatives_dir, bids_subject, bids_session)
        subject_dir.mkdir(parents=True, exist_ok=True)

        # Existing NIDM file to append to. Always the pristine input -- never a
        # nidm.ttl left in the output directory by an earlier attempt, which
        # would double-add this subject's measurements on a retry.
        existing_nidm_file = None
        if nidm_input_file and Path(nidm_input_file).exists():
            existing_nidm_file = Path(nidm_input_file)

        # Segmentation outputs live under sub-*/[ses-*/]{anat,stats}/
        seg_base = f"sub-{bids_subject}"
        if bids_session:
            seg_base += f"_ses-{bids_session}"

        anat_dir = subject_dir / "anat"
        stats_dir = subject_dir / "stats"

        seg_path = anat_dir / f"{seg_base}_space-orig_dseg.nii.gz"
        label_stats = stats_dir / f"{seg_base}_antslabelstats.csv"
        brain_vols = stats_dir / f"{seg_base}_antsbrainvols.csv"

        # Check if required files exist
        required_files = [seg_path, label_stats, brain_vols]
        for file_path in required_files:
            if not file_path.exists():
                logger.error(f"Required file not found: {file_path}")
                return False

        # The product is always <subject_dir>/nidm.ttl, whether or not there was
        # an input NIDM file to augment.
        nidm_output = subject_dir / "nidm.ttl"

        label_stats_str = str(label_stats.absolute())
        brain_vols_str = str(brain_vols.absolute())
        seg_path_str = str(seg_path.absolute())
        nidm_output_str = str(nidm_output.absolute())

        # Construct the command to run ants_seg_to_nidm.py.
        # NOTE: -subjid is the participant identifier used to match/attach the
        # subject inside the NIDM graph; ants_seg_to_nidm has no -session
        # option, so session identity is carried by the output directory.
        cmd = [
            sys.executable, "-c", CONVERTER_BOOTSTRAP,
            "-f", f"{label_stats_str},{brain_vols_str},{seg_path_str}",
            "-subjid", converter_subject_id(bids_subject),
            "-o", nidm_output_str
        ]

        # Versions of the software that produced the stats, recorded in the
        # NIDM. Not passed when unknown: the converter then writes none.
        if version_info is None:
            version_info = get_version_info(APP_VERSION)
        cmd.extend(converter_version_options(version_info))

        label_protocol = LABEL_PROTOCOL_BY_METHOD.get(method)
        if label_protocol is None:
            if method is not None:
                logger.warning(
                    f"No label protocol registered for method {method!r}; naming "
                    "structures with the FreeSurfer table. If this method does not "
                    "emit FreeSurfer aseg ids the structure names will be wrong."
                )
        else:
            cmd.extend(["--label-protocol", label_protocol])

        # Add existing NIDM file if available
        if existing_nidm_file:
            cmd.extend(["--nidm", str(existing_nidm_file.absolute()), "--forcenidm"])
            # Name the T1w that was segmented, so the converter links the stats
            # to that acquisition; with several anatomical acquisitions and no
            # name it links none.
            if input_file is not None:
                cmd.extend(["-acq_filename", Path(input_file).name])

        logger.info(f"Converting segmentation to NIDM for {log_prefix}")
        if existing_nidm_file:
            logger.info(f"Adding data to existing NIDM file: {existing_nidm_file}")
        logger.info(f"NIDM will be written to: {nidm_output_str}")
        logger.info(f"Running command: {shlex.join(cmd)}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            logger.error(f"Error in NIDM conversion: {result.stderr}")
            if result.stdout:
                logger.error(f"ants_seg_to_nidm output: {result.stdout}")
            return False

        # A run the converter completes with reduced provenance (stats not
        # linked to an acquisition, a new subject agent under --forcenidm) is
        # reported only on stderr, so log every line of it.
        for line in (result.stderr or "").splitlines():
            if line.strip():
                logger.warning(f"ants_seg_to_nidm: {line.strip()}")

        if not nidm_output.exists():
            logger.error(f"NIDM conversion reported success but {nidm_output} was not written")
            return False

        logger.info(f"NIDM conversion complete for {log_prefix}")
        for produced in sorted(subject_dir.glob("*.ttl")):
            logger.info(f"  - {produced.name} ({produced.stat().st_size} bytes)")
        if verbose:
            logger.debug(f"NIDM conversion output: {result.stdout}")
        return True

    except Exception as e:
        logger.error(f"Error in NIDM conversion for {log_prefix}: {str(e)}")
        return False

def process_participant(args, logger):
    """Run the participant level analysis, including BABS session-wise jobs.

    BABS always passes the positional level `participant`, even for a project
    initialised at the session level, and supplies the session as
    --session-label. That combination is a session job, so it goes to
    process_session; without a session label this is a single-session run.
    """
    if args.session_label:
        logger.info("Session label given with participant level; processing that session")
        return process_session(args, logger)

    logger.info("Starting participant level analysis (single-session dataset)")

    # Initialize app
    layout, segmenter, derivatives_dir, nidm_input_dir = initialize(args)
    
    # Get subject to process
    available_subjects = layout.get_subjects()
    participant_label = args.participant_label
    # Normalize participant label - strip "sub-" if present for consistency
    if participant_label.startswith('sub-'):
        bids_subject = participant_label[4:]
    else:
        bids_subject = participant_label
    participant_label = f"sub-{bids_subject}"  # Ensure full label for logging
    
    if bids_subject not in available_subjects:
        logger.error(f"Subject {participant_label} not found in dataset")
        return 1
    
    # For participant level: process single session (no session folders expected)
    bids_session = None
    
    logger.info(f"Processing single-session data for subject {participant_label}")

    job_input, status = apply_input_choice(
        args, derivatives_dir, bids_subject, bids_session, logger)
    if status is not None:
        return status

    # Look the NIDM input up before segmenting: an unfetched annex file, or one
    # the converter would refuse because it cannot find this subject in it, is
    # an error, and it should cost seconds, not a GPU segmentation.
    nidm_input_file = None
    if not args.skip_nidm:
        nidm_input_file = find_nidm_input_file(
            nidm_input_dir, bids_subject, session_id=None, logger=logger)
        if nidm_input_file:
            logger.info(f"Found NIDM input file: {nidm_input_file}")
            if fail_on_nidm_input_without_subject(
                    nidm_input_file, bids_subject, participant_label, logger):
                return 1

    if job_input:
        remove_input_warnings(
            logger, subject_output_dir(derivatives_dir, bids_subject, bids_session))

    success = True
    table_failure = None
    segmented = False
    
    # Run ANTs segmentation (unless skipped)
    if args.skip_ants:
        logger.info("Skipping ANTs segmentation (--skip-ants flag set)")
        # Use existing ANTs derivatives if provided
        if args.ants_input:
            derivatives_dir = Path(args.ants_input)
            logger.info(f"Using existing ANTs derivatives from: {derivatives_dir}")
        table_failure = write_label_table_for_existing_dseg(
            logger, derivatives_dir, bids_subject, bids_session, args.method)
        if table_failure:
            success = False
    else:
        # Run segmentation
        segmented = segmenter.run_subject(participant_label, None, method=args.method,
                                          choice=job_input.choice)
        if segmented:
            logger.info(f"Segmentation completed for subject {participant_label}")
        else:
            success = False
            logger.error(f"Segmentation failed for subject {participant_label}")
    
    anat_choice = resolve_anat_choice(args, segmenter, derivatives_dir,
                                      bids_subject, bids_session, logger)
    input_file = anat_choice.chosen

    # Versions of what produced the segmentation (the recorded ones under --skip-ants)
    version_info = segmentation_version_info(
        args, subject_output_dir(derivatives_dir, bids_subject, bids_session), APP_VERSION)

    # Convert segmentation to NIDM if requested and segmentation succeeded (or skipped)
    if success and not args.skip_nidm:
        success = nidm_conversion(
            logger=logger,
            derivatives_dir=derivatives_dir,
            bids_subject=bids_subject,
            nidm_input_file=nidm_input_file,
            bids_session=bids_session,
            verbose=args.verbose,
            input_file=input_file,
            method=args.method,
            version_info=version_info,
        )
    
    finish_job(
        logger, args, job_input, segmented, derivatives_dir, bids_subject,
        bids_session,
        succeeded=success,
        nidm_written=(not args.skip_nidm) and success,
        anat_choice=anat_choice,
        failure_reason=_failure_reason(segmenter) or table_failure,
        version_info=version_info,
    )

    logger.info(f"Participant level analysis complete. Processing {'succeeded' if success else 'failed'}")

    return 0 if success else 1

def process_session(args, logger):
    """Run the session level analysis for multi-session datasets.

    Note: BABS schedules each session as a separate task, so this processes
    ONE session per task execution.
    """
    logger.info("Starting session level analysis (multi-session dataset)")

    # Initialize app
    layout, segmenter, derivatives_dir, nidm_input_dir = initialize(args)
    
    # Get subject to process
    available_subjects = layout.get_subjects()
    participant_label = args.participant_label
    # Normalize participant label - strip "sub-" if present for consistency
    if participant_label.startswith('sub-'):
        bids_subject = participant_label[4:]
    else:
        bids_subject = participant_label
    participant_label = f"sub-{bids_subject}"  # Ensure full label for logging
    
    if bids_subject not in available_subjects:
        logger.error(f"Subject {participant_label} not found in dataset")
        return 1
    
    # For session level: --session-label is required by BABS
    if not args.session_label:
        logger.error("--session-label is required for session level analysis")
        return 1
    
    # Normalize session label
    session_label = args.session_label
    if session_label.startswith('ses-'):
        bids_session = session_label[4:]
    else:
        bids_session = session_label
    session_label = f"ses-{bids_session}"  # Ensure full label for logging
    
    # Validate session exists
    available_sessions = layout.get_sessions(subject=bids_subject)
    if bids_session not in available_sessions:
        logger.error(f"Session {session_label} not found for subject {participant_label}")
        return 1
    
    logger.info(f"Processing session {session_label} for subject {participant_label}")

    job_input, status = apply_input_choice(
        args, derivatives_dir, bids_subject, bids_session, logger)
    if status is not None:
        return status

    # Look the NIDM input up before segmenting: an unfetched annex file, or one
    # the converter would refuse because it cannot find this subject in it, is
    # an error, and it should cost seconds, not a GPU segmentation.
    nidm_input_file = None
    if not args.skip_nidm:
        nidm_input_file = find_nidm_input_file(
            nidm_input_dir, bids_subject, session_id=bids_session, logger=logger)
        if nidm_input_file:
            logger.info(f"Found NIDM input file: {nidm_input_file}")
            if fail_on_nidm_input_without_subject(
                    nidm_input_file, bids_subject,
                    f"{participant_label} {session_label}", logger):
                return 1

    if job_input:
        remove_input_warnings(
            logger, subject_output_dir(derivatives_dir, bids_subject, bids_session))

    success = True
    table_failure = None
    segmented = False
    
    # Run ANTs segmentation (unless skipped)
    if args.skip_ants:
        logger.info("Skipping ANTs segmentation (--skip-ants flag set)")
        # Use existing ANTs derivatives if provided
        if args.ants_input:
            derivatives_dir = Path(args.ants_input)
            logger.info(f"Using existing ANTs derivatives from: {derivatives_dir}")
        table_failure = write_label_table_for_existing_dseg(
            logger, derivatives_dir, bids_subject, bids_session, args.method)
        if table_failure:
            success = False
    else:
        # Run segmentation
        segmented = segmenter.run_subject(
            participant_label, session_label, method=args.method,
            choice=job_input.choice)
        if segmented:
            logger.info(f"Segmentation completed for session {session_label}")
        else:
            success = False
            logger.error(f"Segmentation failed for session {session_label}")
    
    anat_choice = resolve_anat_choice(args, segmenter, derivatives_dir,
                                      bids_subject, bids_session, logger)
    input_file = anat_choice.chosen

    # Versions of what produced the segmentation (the recorded ones under --skip-ants)
    version_info = segmentation_version_info(
        args, subject_output_dir(derivatives_dir, bids_subject, bids_session), APP_VERSION)

    # Convert segmentation to NIDM if requested and segmentation succeeded (or skipped)
    if success and not args.skip_nidm:
        success = nidm_conversion(
            logger=logger,
            derivatives_dir=derivatives_dir,
            bids_subject=bids_subject,
            nidm_input_file=nidm_input_file,
            bids_session=bids_session,
            verbose=args.verbose,
            input_file=input_file,
            method=args.method,
            version_info=version_info,
        )
    
    finish_job(
        logger, args, job_input, segmented, derivatives_dir, bids_subject,
        bids_session,
        succeeded=success,
        nidm_written=(not args.skip_nidm) and success,
        anat_choice=anat_choice,
        failure_reason=_failure_reason(segmenter) or table_failure,
        version_info=version_info,
    )

    logger.info(f"Session level analysis complete. Processing {'succeeded' if success else 'failed'}")

    return 0 if success else 1


def main():
    """Main function to coordinate the workflow."""
    args = parse_arguments()
    
    # Set up logging
    log_dir = os.path.join(args.output_dir, 'logs')
    logger = setup_logger(log_dir, args.verbose)
    
    logger.info("Starting ANTs BIDS App")
    logger.info(f"BIDS directory: {args.bids_dir}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info(f"Analysis level: {args.analysis_level}")
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        if args.check_inputs:
            # Returns before initialize(), which reads the dataset with pybids and
            # creates the segmenter, and that needs a GPU.
            return run_input_check(args, logger)
        if args.analysis_level == 'participant':
            return process_participant(args, logger)
        elif args.analysis_level == 'session':
            return process_session(args, logger)
        else:
            logger.error(f"Unsupported analysis level: {args.analysis_level}")
            return 1
    except Exception as e:
        logger.error(f"Error in {args.analysis_level} level analysis: {str(e)}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
