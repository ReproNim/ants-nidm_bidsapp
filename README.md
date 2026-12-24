# ANTs BIDS App

A BIDS App for ANTs-based brain segmentation with NIDM outputs.

## Overview

This BIDS App segments a T1-weighted MRI into about 100 labelled brain
structures (DKT31 cortical regions plus subcortical structures) with
multi-atlas joint label fusion, and writes per-structure volumes as CSV and as
NIDM (RDF/Turtle) so the results can be pooled and queried across studies.

For each subject (or subject and session) the pipeline:

1. picks the T1w image to process (see
   [Choosing the input image](#choosing-the-input-image));
2. corrects intensity bias with N4 and extracts the brain with
   `antsBrainExtraction.sh` (ANTs);
3. registers each of the 20 OASIS-TRT-20 atlases to the subject on the GPU
   ([FireANTs](https://github.com/rohitrango/FireANTs));
4. fuses the 20 warped label maps into one segmentation with ANTsPy
   `joint_label_fusion`;
5. writes the segmentation, per-label volumes, brain volume and NIDM.

Two methods are available:

| `--method` | What it does | Use it for |
|---|---|---|
| `fusion` (default) | 20 atlas registrations and a joint-fusion vote in subject space | results you will analyse |
| `quick` | one registration to the OASIS-30 template, then warps that template's pre-computed label map | fast checks; less accurate |

The two methods number subcortical structures differently (see
[Label numbering](#label-numbering)); do not mix their outputs.

## Features

- BIDS-compliant input/output, single- and multi-session datasets
- N4 bias field correction and brain extraction (ANTs)
- GPU-accelerated registration via FireANTs
- Joint label fusion voting (ANTsPy `joint_label_fusion`)
- NIDM outputs that extend an existing per-subject NIDM file
- Docker and Apptainer/Singularity images; a ready-made BABS configuration

## Requirements: a GPU is mandatory

**Breaking change.** Every registration in this app now runs on FireANTs, on
the GPU. Both `--method fusion` and `--method quick` need a visible CUDA
device -- `quick` too, because the subject-to-template registration it depends
on moved along with the fusion loop.

With no visible GPU the app **exits immediately** with `DeviceUnavailable`,
before reading any image (the input check, `--check-inputs`, needs no GPU; see
[Choosing the input image](#choosing-the-input-image)). It does not fall back to
CPU: FireANTs on CPU is slower than the ANTs code it replaced, so a silent
fallback inside a BABS array would turn a fast job into a many-hour one while
still exiting 0.
`--device cpu` remains available as an explicit opt-in for tests and small
debugging runs.

In practice this means:

- **Apptainer/Singularity:** pass `--nv`. `run_container.sh` already does.
- **Docker:** pass `--gpus all`. `run_container.sh` already does.
- **Slurm:** request a GPU, e.g. `--gres=gpu:1` on a GPU partition.
- **A writable `/work` bind.** The image sets `TMPDIR=/work` and the app puts
  its registration scratch (~1-2 GB per subject, deleted after use) there.
  `run_container.sh` mounts it.

```bash
# Slurm + Apptainer
sbatch --partition <gpu-partition> --gres=gpu:1 --cpus-per-task 8 --mem 48G \
  --wrap "apptainer run --nv \
    -B /path/to/bids:/bids:ro -B /path/to/out:/out -B \$TMPDIR:/work \
    ants-nidm_bidsapp.sif /bids /out participant \
      --participant-label 01 --method fusion --device cuda --num-threads 8"
```

**What did not change.** FireANTs does registration and nothing else. N4 bias
correction, `antsBrainExtraction.sh` and the `joint_label_fusion` voting still
run on ANTs 2.5.4 / ANTsPy, which the container still ships.

**Resources per subject.** One GPU with about 20 GB of free memory at the
default `--fireants-batch-size 5` (lower it on smaller cards), up to ~18 GB of
RAM for the fusion vote, and 1-2 GB of scratch.

## Installation

### Container Images

Pre-built images will be available once the app is published to Docker Hub. For now, please build from source (see below).

### From Source

```bash
git clone --recursive https://github.com/ReproNim/ants-nidm_bidsapp.git
cd ants-nidm_bidsapp
pip install -r requirements.txt
pip install --no-deps -e src/ants_seg_to_nidm
pip install -e .
```

`--recursive` fetches the NIDM converter, which is a git submodule at
`src/ants_seg_to_nidm`; without it that directory is empty and the NIDM
conversion step fails. In an existing clone, run
`git submodule update --init --recursive`. The install order matches the
container recipes: `requirements.txt` first, which pins the NIDM stack
(PyNIDM 5.0.0, rdflib 7), then the converter with `--no-deps`, so that
`requirements.txt` alone decides the installed versions (the converter itself
accepts PyNIDM 4.5 and 5). PyNIDM 5.0.0 needs Python 3.10 or newer.

### Building Containers from Source

This BIDS App follows standard BIDS Apps practices with a Dockerfile as the primary container definition. For HPC environments without Docker, we also provide a native Singularity definition file.

#### Building with Docker (on systems with Docker installed)

```bash
# Using the setup.py helper script
python setup.py docker

# Or directly with Docker
docker build --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t ants-nidm_bidsapp:latest .

# Save for transfer to HPC (if needed)
docker save ants-nidm_bidsapp:latest -o ants-nidm_bidsapp.tar
```

#### Building with Singularity/Apptainer (for HPC environments)

```bash
# Direct build from Singularity definition file
# The --fakeroot flag is required on HPC systems without root access
apptainer build --fakeroot --build-arg GIT_COMMIT=$(git rev-parse HEAD) ants-nidm_bidsapp.sif Singularity

# Or using the setup.py helper
python setup.py singularity
```

#### Converting Docker to Singularity

If you have a Docker image (either built locally or from a tar file):

```bash
# From a saved Docker tar file
singularity build ants-nidm_bidsapp.sif docker-archive://ants-nidm_bidsapp.tar

# From local Docker daemon (requires Docker)
singularity build ants-nidm_bidsapp.sif docker-daemon://ants-nidm_bidsapp:latest
```

## Usage

### Quickstart (container, recommended)

Build the container once (see above), then run one subject with the bundled
wrapper — it sets up the binds and writable scratch the image expects:

```bash
./run_container.sh ants-nidm_bidsapp.sif /path/to/bids /path/to/output 01
```

The wrapper works with an Apptainer/Singularity `.sif` file or a Docker image
name, and passes any extra arguments to the app. It mounts an explicit
`--nidm-input-dir` read-only (refusing one that is the output directory or
inside it) and passes its absolute path on:

```bash
./run_container.sh ants-nidm_bidsapp.sif /path/to/bids /path/to/output 01 \
  --num-threads 8 --nidm-input-dir /path/to/nidm --verbose
```

The wrapper passes `--nv` (Apptainer) or `--gpus all` (Docker) for you and
mounts a writable scratch directory at `/work`.

RAM for joint label fusion is still up to ~18 GB -- the voting stage is
unchanged ANTsPy. Wall-clock is dominated by the twenty atlas registrations,
which now run on the GPU instead of on 8-16 CPU threads.

### Basic Usage

```bash
ants-nidm bids_dir output_dir participant --participant-label 01
```

### Advanced Options

```bash
# Full pipeline with all options
ants-nidm bids_dir output_dir participant \
  --participant-label 01 \
  --session-label pre \
  --modality T1w \
  --nidm-input-dir /path/to/nidm/inputs \
  --num-threads 4 \
  --verbose
```

### NIDM-Only Mode (Skip ANTs)

If you have already run ANTs segmentation and only want to generate NIDM outputs:

```bash
# Run only NIDM conversion using existing ANTs results
ants-nidm bids_dir output_dir participant \
  --participant-label 01 \
  --skip-ants \
  --ants-input /path/to/existing/ants-seg \
  --method fusion \
  --nidm-input-dir /path/to/nidm/inputs
```

`--method` is required here and must name the method that produced
`--ants-input`: `fusion` and `quick` number subcortical structures differently,
and the wrong one gives a valid NIDM file with wrong structure names.

### Running under BABS

[`examples/babs-ants-nidm-bids-study.yaml`](examples/babs-ants-nidm-bids-study.yaml)
is a complete BABS configuration. It uses the BIDS-study project layout from
[PennLINC/babs#369](https://github.com/PennLINC/babs/pull/369); delete its three
`*_path` settings to keep BABS's legacy layout. Two of its settings are required:

- `zip_foldernames: {${subid}: ...}`, so each job zips its own `sub-<id>/`
  folder. An app-name entry puts every subject's NIDM on the same path, and all
  but the first are lost when the zips are merged.
- `--nv` in `singularity_args` and `--gres=gpu:1` in the job resources, because
  registration needs a GPU.

BABS passes the positional level `participant` even for a project initialised
at the session level, and gives the session through `$SESSION_SELECTION_FLAG`.
When `--session-label` comes with `participant`, the app processes that session
only, as it would at the `session` level.

To give the jobs your choice of input images, see
[Choosing the input image](#choosing-the-input-image).

## Running it on your own dataset

A checklist for a new dataset.

1. **Validate the BIDS layout.** The app reads `sub-<id>/anat/` or
   `sub-<id>/ses-<id>/anat/`. It indexes the dataset with pybids, which
   validates file names unless you pass `--skip-bids-validation`.
2. **Check the inputs** with `--check-inputs`, before any GPU job. It lists the
   sessions where the choice of T1w is unclear. See
   [Choosing the input image](#choosing-the-input-image).
3. **Choose the analysis level.** A dataset without `ses-` folders runs at
   `participant` level, one job per subject. A dataset with `ses-` folders
   runs one job per session: `session --participant-label X --session-label Y`,
   or `participant` plus `--session-label` (what BABS passes).
4. **Point it at existing NIDM, if you have it.** With `--nidm-input-dir` the
   app adds its measures to each subject's NIDM file instead of starting a new
   one. Without the flag it looks in `<bids_dir>/../NIDM`. If nothing is found
   it writes a new `nidm.ttl`; if the file it finds does not contain the
   subject, the job fails before segmentation. See [NIDM input](#nidm-input).
5. **Run one subject first** with `run_container.sh` or
   `scripts/diag_babs_scratch.sbatch` (it checks the outputs for you), then
   the rest, under BABS or as a job array.
6. **Check the numbers, not just the exit code.** A run can exit 0 with a
   wrong segmentation. `scripts/check_label_volume_plausibility.py
   <output_dir>` compares every structure with its range in the 20 atlases and
   flags anything far outside it (add `--protocol freesurfer` for `quick`
   outputs). It counts voxels against the 1 mm atlases, so it is only
   meaningful for inputs near 1 mm. Look at a few `dseg` images over their T1w.

**Scope.** The atlases are the 20 adult OASIS-TRT-20 brains. The app has not
been validated on young children, on brains with large lesions or resections,
or on non-human data.

### Choosing the input image

A subject or session may hold several T1w images, for example
`sub-01_ses-1_run-1_T1w.nii.gz` next to `sub-01_ses-1_acq-hires_run-1_T1w.nii.gz`.
Exactly one is segmented. Most datasets need no extra step. `--check-inputs`
finds the sessions where you may want to choose yourself.

#### The default rule

1. Skip images with any voxel dimension above `--max-voxel-size` (default
   2 mm). They are too coarse for a cortical parcellation. A BIDS label says
   nothing about resolution: ABIDE II UCLA_Long's `acq-hires` T1w is
   1.5 x 1.5 x 4 mm.
2. Prefer a name with no `acq-`. An `acq-` label marks a variant of the
   acquisition, so the image without one is taken as the standard scan.
3. Then prefer a name with no other optional entity (`ce-`, `rec-`, ...). These
   mark images acquired or processed differently, such as with a contrast agent.
4. Then take the lowest `run-` number (no `run-` counts as run 0). The lowest
   run is a predictable choice, not a quality judgment. A later run may be
   better, for example when a scan was repeated because of motion.
5. Then go by file name, so that the same image is picked every time.

A damaged image (its header cannot be read) ranks after all readable ones. An
image that is not downloaded keeps its place (see
[Data not downloaded](#data-not-downloaded)).

#### Flags

The check flags a session with one or more of these codes:

| Flag | Meaning | Needs a decision |
|---|---|---|
| `several_runs` | steps 2 and 3 leave several images that differ only in their run number | yes |
| `several_variants` | steps 2 and 3 leave several images that differ in something else, such as two `acq-` or two `rec-` variants | yes |
| `contrast` | the default image has a `ce-` (contrast agent) label | yes |
| `odd_dimensions` | the default image is under 100 mm or over 400 mm along some side, so it may not show a whole head | yes |
| `unreadable` | an image is damaged | yes |
| `no_usable_image` | the `anat` folder has no T1w image, or all are too coarse | yes, to leave the session out |
| `only_acq` | the only usable image has an `acq-` label | no |

The check reads file names and image headers. **It cannot find a bad scan:** a
single image with heavy motion or an artifact passes. For an image that is not
downloaded it has only the name, so the voxel size and dimensions are not
checked.

#### Example

**1. Check the dataset.** It needs no GPU, so run the container without `--nv`:

```bash
mkdir -p /path/to/output
apptainer run -B /path/to/bids:/bids:ro -B /path/to/output:/out \
  ants-nidm_bidsapp.sif /bids /out participant --check-inputs
```

With Docker, leave out `--gpus`. `-u` makes you the owner of the files, so you
can edit the table:

```bash
mkdir -p /path/to/output
docker run --rm -u "$(id -u):$(id -g)" \
  -v /path/to/bids:/bids:ro -v /path/to/output:/out \
  ants-nidm_bidsapp:latest /bids /out participant --check-inputs
```

Add `--participant-label` to check one subject. The check does not take
`--session-label`; it covers every session. If your jobs will use
`--max-voxel-size` or `--modality`, give the check the same values.

The exit status says what is next:

| Status | Meaning |
|---|---|
| 0 | nothing needs a decision |
| 3 | some sessions need a decision, or rows match no session (or, with `--participant-label`, rows of other subjects have mistakes) |
| 1 | error, for example a mistake in the table |
| 2 | mistake in the command line |

**2. Look.** The check writes to `/path/to/output/input_check/`:

- `summary.txt`: counts and what to do next (also printed);
- `index.html`: the images of each session that needs a decision, side by side;
- `input_choices.tsv`: one row per image of each session that needs a decision.

The pictures show participants' faces and brains. **Treat `input_check/` like
the raw data and do not publish it.** Drawing pictures of large images needs
memory, because four images are read at a time. `--no-pictures` skips them.

**3. Edit `input_choices.tsv`** in a text editor or spreadsheet program, and keep
it tab-separated. `default` marks the image the rule picks. `use` marks the
image the job will segment. For each session that needs a decision:

| To | Edit |
|---|---|
| accept the default | set `reviewed` to `yes` on the session's rows |
| use another image | move the `yes` in `use` to that image's row and set `reviewed` to `yes` on that row |
| leave the session out | set `use` to `no` on all its rows and `reviewed` to `yes` |

With an image marked, `reviewed` = `yes` counts only on that image's row. A
`yes` on other rows only is a mistake: move the `yes` in `use`, or set
`reviewed` to `yes` on the marked image's row.

In a session with no image marked (a damaged default is not marked), setting
`reviewed` to `yes` on its rows leaves the session out.

If `reviewed` says `changed`, images were added or removed, or the default
changed, since an earlier check. Make sure the right image is marked, then set
`reviewed` to `yes` on that image's row.

Write ids with `sub-` and `ses-`, as the check writes them. Spreadsheet
programs drop leading zeros from an id such as `0051456`. The check and the jobs
stop at a row whose `filename` path is not in the folder of its `participant_id` and
`session_id`, and name the line. If a row you edited or added belongs to no
session of the dataset, the check keeps it, names the session and exits with
status 3 until you correct or delete the rows, or restore the session's folder.
Rows nobody edited, or only accepted in bulk, are removed when their session is
gone.

For example, this accepts the default for `sub-01`, uses run 2 for `sub-02`
and leaves `sub-03` out (only some columns are shown):

```
participant_id  filename                             default  use  reviewed
sub-01          sub-01/anat/sub-01_run-1_T1w.nii.gz  yes      yes  yes
sub-01          sub-01/anat/sub-01_run-2_T1w.nii.gz  no       no   yes
sub-02          sub-02/anat/sub-02_run-1_T1w.nii.gz  yes      no   no
sub-02          sub-02/anat/sub-02_run-2_T1w.nii.gz  no       yes  no
sub-03          sub-03/anat/sub-03_run-1_T1w.nii.gz  yes      no   yes
sub-03          sub-03/anat/sub-03_run-2_T1w.nii.gz  no       no   yes
```

To accept all open defaults at once, run the check with
`--accept-default-inputs`. The table then says `bulk`, and jobs for these
sessions still warn.

To decide about a session that has no rows, for example because of a bad scan,
add one row with all the columns. Fill in `participant_id`, `session_id` (`n/a`
without session folders), `filename` (the path from the BIDS folder), `use` and
`reviewed`, and leave the other cells empty:

| To | `filename` | `use` | `reviewed` |
|---|---|---|---|
| leave the session out | any image of the session | `no` | `yes` |
| use another image | the image to use | `yes` | `yes` |

The check adds the session's other images and fills in the empty cells.

**4. Run the check again** until it exits with status 0. It keeps your choices.
It copies the previous table to a backup with the date and time in its name.
Columns you add, such as notes, are not kept in the table, only in that backup.

**5. Run the jobs** with `--input-choices`:

```bash
./run_container.sh ants-nidm_bidsapp.sif /path/to/bids /path/to/output 01 \
  --input-choices /path/to/output/input_check/input_choices.tsv
```

For a dataset with sessions, add `--session-label` to the job command. A table
kept elsewhere must be mounted in the container.

**Under BABS,** finish the check and your choices before `babs init`, because
BABS copies the table into the project once, at that step. Later edits to the
original do not reach the jobs. To change the table later, edit the project's
copy, `code/input_choices.tsv`, check it, then run
`babs sync-code /path/to/project`; only jobs that start afterwards use the new
table. To check it, copy it to `<output_dir>/input_check/input_choices.tsv`,
which is the table the check reads, run the check without `--participant-label`
until it exits with status 0, and copy the checked table back to
`code/input_choices.tsv`. Run the check on your BIDS dataset as above, and add
this to the
[BABS configuration](examples/babs-ants-nidm-bids-study.yaml):

```yaml
imported_files:
    - original_path: "/path/to/output/input_check/input_choices.tsv"
      analysis_path: "code/input_choices.tsv"

bids_app_args:
    # ... the other arguments, and:
    --input-choices: "code/input_choices.tsv"
```

Keep the copy under `code/`: a job checks out only the project's `code/` and
`containers/` folders.

#### Jobs

| The session | The job |
|---|---|
| has no flag that needs a decision and no rows in the table | segments the default, without a warning |
| has your decision for an image | segments that image, without a warning |
| needs a decision, and there is no table or no rows for it | segments the default and warns |
| needs a decision, and its rows still mark the default but are not reviewed, or say `bulk` | segments the marked image and warns |
| says `changed` and has an image marked | segments it and warns |
| is left out | does not segment; exits 0; records the session as skipped |
| is left out, but outputs of an earlier run are there | fails and changes nothing |
| has no image marked and is not reviewed, or has a mistake in its rows | fails before segmentation |

For a session that has rows in the table, a job also warns when the folder holds
an image the table does not list, or when a default you did not review is no
longer the default. A session where no image
can be used runs as it would without a table and fails, unless you leave it out.

A left-out session's folder holds `processing_summary.json` but no `nidm.ttl`,
so scripts that collect results must allow for that. Its job still needs a GPU
to start.

#### Finding affected subjects

A job that warns and segments successfully writes `input_warnings.txt` next to
its outputs, saying which image it used and which it did not. To list these
subjects and sessions (under BABS, unzip the results first):

```bash
find /path/to/output -name input_warnings.txt
```

`processing_summary.json` also has an `input_choice` entry, with or without a
warning: `decided_by` (`default`, `user` or `bulk`), `flags` and `warnings`. The
summary also names the chosen file (`input_file`) and the others
(`inputs_not_used`, `inputs_too_coarse` with voxel sizes). When a job cannot
segment the image or write its label table, the summary gives the reason
(`failure_reason`). A failed NIDM conversion records no reason there. The
segmentation's sidecar names the file in `Sources`. `--skip-ants` keeps the
earlier `input_choice` only if the earlier summary names that same file and gives
no `failure_reason`; otherwise the new summary has no `input_choice`.

#### Data not downloaded

In a DataLad dataset, a file may be only a link until you run `datalad get`.
The check lists `datalad get` commands in `summary.txt`, for sessions that have
rows in the table:

- a session that still needs a decision: all its images that are not downloaded;
- a session with an image chosen: that image, if it is not downloaded.

After `datalad get`, run the check again. Once the headers can be read, the
flags and the default can change.

A job whose chosen image is not downloaded fails and names the command. It does
not use another image instead.

### NIDM input

`--nidm-input-dir` is searched most specific first. A session run first tries:

1. `<dir>/sub-<id>/ses-<ses>/nidm.ttl`
2. `<dir>/sub-<id>_ses-<ses>/nidm.ttl`
3. `<dir>/sub-<id>/ses-<ses>/sub-<id>_ses-<ses>.ttl`
4. `<dir>/sub-<id>_ses-<ses>.ttl`

Every run then tries:

1. `<dir>/sub-<id>/nidm.ttl`
2. `<dir>/sub-<id>/sub-<id>.ttl`
3. `<dir>/sub-<id>.ttl`
4. `<dir>/nidm.ttl`

The lookup runs before segmentation. If the directory exists but none of
these is present, the app logs a warning and writes a `nidm.ttl` without the
subject's demographics or input provenance. If the first one present is a
symlink with no content behind it (a datalad/git-annex clone before
`datalad get`), the run fails instead of treating it as a missing record.
A subject whose id is not in the input NIDM it finds fails the job, before
segmentation, with the converter's message: the file holds other subjects
but not this one (ids are compared without `sub-` and leading zeros), or
several nodes with its id and not exactly one of them owning an anatomical
MRI acquisition, or several matching nodes that store the id differently
(`sub-01` and `001`), even when exactly one of them owns the acquisition. An
input with no subjects at all is not an error; the
subject is added to it.

A `--nidm-input-dir` given on the command line must be an existing, non-empty
directory the app can search; otherwise the app exits with a usage error before
reading any image. An empty directory is usually a datalad subdataset that was
never installed (`datalad get -n <path>` installs it, and `datalad get <path>`
then fetches the NIDM files, which the app also needs) or an empty mount. Inside a container that means the directory must be mounted:
`run_container.sh` binds it read-only for you at its resolved path (with
symlinks followed) and passes that path to the app, unless it resolves to a
directory inside `<bids_dir>`, which is mounted already; it refuses a
directory that is the output directory or inside it. A hand-written `docker run`
needs its own `-v`, and so does an `apptainer run` unless the directory is
under a path Apptainer mounts by default (`$HOME`, the current directory and
`/tmp`, when neither `--no-home` nor `--contain` is given) or a site bind. When the flag is left out, a
missing `<bids_dir>/../NIDM` is not an error: the app writes a new `nidm.ttl`.

Two consequences of these rules:

- In a datalad dataset the NIDM files are symlinks into the dataset's
  `.git/annex`. If `--nidm-input-dir` is a subdirectory of the dataset (say
  `<ds>/derivatives/nidm`) rather than its root, the links point above the
  mounted directory, so inside the container they lead nowhere and the app
  asks you to run `datalad get` even though the content is present. Either
  give the dataset's annex a mount too (with `run_container.sh` on Apptainer,
  `APPTAINER_BIND=<ds>:<ds>:ro`, where `<ds>` is the dataset's resolved path,
  as `cd <ds> && pwd -P` prints it) or run `datalad unlock` on the NIDM files so
  they are regular files.
- To write a new `nidm.ttl` while `<bids_dir>/../NIDM` exists, a missing or
  empty directory no longer works. Pass a directory that holds none of the
  files listed above (one with only a README in it, for example): the app
  logs the warning and starts a new `nidm.ttl`.

### Command-line Arguments

**Required:**
- `bids_dir`: Path to the BIDS dataset
- `output_dir`: Path where outputs will be stored
- `analysis_level`: Level of the analysis (`participant` or `session`)

An empty or blank `bids_dir` or `output_dir` (an unset variable in a job script)
is a usage error, in the app and in `run_container.sh`; an empty one would
otherwise mean the current directory.

**Participant/Session Selection:**
- `--participant-label`, `--participant_label`: Label of the participant to analyze (with or without "sub-" prefix)
- `--session-label`, `--session_label`: Label of the session to analyze (with or without "ses-" prefix)

**Processing Options:**
- `--modality`: Imaging modality to process (default: T1w)
- `--max-voxel-size`: skip input images with any voxel dimension above this,
  in mm (default: 2.0); the subject fails if none is fine enough
- `--check-inputs`: only look for sessions where the choice of input image is
  unclear, then stop; needs no GPU (see
  [Choosing the input image](#choosing-the-input-image))
- `--accept-default-inputs`: with `--check-inputs`, accept all open defaults
- `--no-pictures`: with `--check-inputs`, do not draw pictures
- `--input-choices FILE`: the `input_choices.tsv` with your choices, for a job
- `--method`: Segmentation method - `quick` or `fusion` (default: fusion)
- `--num-threads`: Number of threads to use for processing (default: 1). Applies
  to the ANTs stages (N4, brain extraction, fusion voting) via
  `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS`; registration runs on the GPU.

**Registration Options (FireANTs):**
- `--device`: `cuda` or `cpu` (default: `cuda`). `cuda` with no visible GPU
  raises `DeviceUnavailable` before any processing; there is no automatic
  fallback. `cpu` is an explicit opt-in for debugging and is much slower than
  the ANTs path it replaced.
- `--fireants-batch-size`: how many atlases to register per batch, for
  `--method fusion` (default: `5`; `0` means all twenty at once, which needs
  more than 80 GB of GPU memory). Lower it if GPU memory is tight; results are
  identical, only peak VRAM changes.
- `--label-interpolation`: `genericlabel` or `nearest` (default:
  `genericlabel`). `genericlabel` uses FireANTs' fused CUDA generic-label
  sampler, which returns argmax labels directly. That kernel exists only on
  CUDA, so with `--device cpu` (or an image built without the fused ops) the
  app requests a one-hot warp instead and argmaxes it itself -- same result,
  ~100x the channels, and a warning in the log. `nearest` warps the raw label
  intensities with nearest-neighbour sampling.

**Skip Options:**
- `--skip-nidm`: Skip NIDM conversion step (run ANTs only)
- `--skip-ants`: Skip ANTs segmentation step (run NIDM only, requires `--ants-input`)
- `--skip-bids-validation`: Skip BIDS validation step

**Input Options (for NIDM-only mode):**
- `--ants-input`: Path to existing ANTs segmentation derivatives (required if `--skip-ants`)
- `--method` is also required with `--skip-ants`, set to the method that produced `--ants-input`
- `--nidm-input-dir`: Directory containing existing NIDM files (optional; default `<bids_dir>/../NIDM`). Search order under [NIDM input](#nidm-input)

**Other:**
- `-v`, `--verbose`: Print detailed logs
- `--version`: Print version and exit

## Outputs

The app generates the following output structure. Everything produced for one
subject lives under `sub-XX/` -- that directory is the unit BABS zips, so two
subjects can never write to the same path:

```
output_dir/
├── dataset_description.json                    # Derivative-root metadata (not part of the per-subject zip)
├── input_check/                                # Only from --check-inputs; shows faces, do not publish
│   ├── summary.txt, index.html, pictures/
│   ├── input_choices.tsv                       # Your choices
│   └── input_choices_<date>-<time>.tsv         # Earlier versions of the table
├── sub-XX/                                     # Single-session datasets
│   ├── anat/
│   │   ├── sub-XX_space-orig_dseg.nii.gz       # Label image, in the T1w's space
│   │   ├── sub-XX_space-orig_dseg.tsv          # Label lookup table: index, name
│   │   ├── sub-XX_space-orig_dseg.json         # Sources, SpatialReference: the T1w it came from
│   │   ├── sub-XX_space-orig_label-<id>_probseg.nii.gz   # Per-label posteriors (fusion only)
│   │   └── sub-XX_space-orig_label-<id>_probseg.json     # Sources, SpatialReference, as for the dseg
│   ├── stats/
│   │   ├── sub-XX_antslabelstats.csv           # Label, VolumeInVoxels, Volume_mm3
│   │   └── sub-XX_antsbrainvols.csv            # BVOL, LABELVOL
│   ├── processing_summary.json                 # Success, input file used, input_choice, versions
│   ├── input_warnings.txt                      # Only if the choice of input raised a warning
│   ├── nidm.ttl                                # Input NIDM augmented with ANTs metrics
│   └── ants_cde.ttl                            # Shared CDE vocabulary, shipped alongside
├── sub-YY/
│   └── ses-ZZ/                                 # Multi-session datasets nest a session level
│       ├── anat/, stats/, processing_summary.json, input_warnings.txt
│       ├── nidm.ttl
│       └── ants_cde.ttl
├── tmp/                                        # Only if $TMPDIR was unusable; safe to delete
└── logs/                                       # Processing logs
```

**Volumes.** `BVOL` is the volume of the brain extraction mask. `LABELVOL` is
the sum of all labelled structures. The DKT31 protocol has no cerebral white
matter label, so `LABELVOL` is roughly half of `BVOL` and is not a brain
volume.

**NIDM layout:** the output is always named `nidm.ttl` and subject identity is
carried by the directory. There is deliberately no app-name wrapper directory
and no shared `nidm/` directory: a shared `nidm/nidm.ttl` made every subject's
NIDM collide on one path, and `unzip -n` at BABS merge time silently kept only
the first subject's copy. `ants_cde.ttl` is a static, byte-identical vocabulary
required to resolve the `ants_*` predicates; it is shipped next to `nidm.ttl`
rather than merged into it, matching the sibling FreeSurfer and FSL apps.

### Label numbering

Cortical regions use DKT ids (1002-1035 left, 2002-2035 right) under both
methods. Subcortical ids differ: `fusion` uses the Neuromorphometrics
(BrainCOLOR) numbering of the OASIS-TRT-20 label files, `quick` uses
FreeSurfer aseg numbering. The brain stem, for example, is 35 in one and 16 in
the other, and each id exists in both tables with different meanings. The
NIDM output names structures with the correct table for the method that
produced them. Each `dseg` image has a BIDS lookup table next to it,
`sub-XX[_ses-YY]_space-orig_dseg.tsv`, with columns `index` and `name`: one row
per label present in the image, plus `0` as `Background`. The names are the
ones `nidm.ttl` uses, from the table for the method that made the image. The
app stops with an error rather than write a table if the image holds an id
the method's table does not accept; the message names the protocol that does.
When a run writes a new `dseg` it deletes the table of the old one first, so a
failed rerun never leaves the old table beside the new image. With
`--skip-ants`, the table is written for the existing `dseg` in `--ants-input`
(by the `--method` you give), which is how a derivative made before this table
existed gets one; a refusal there (wrong `--method`) leaves an existing table
untouched. `--ants-input` must be writable under `--skip-ants`: `nidm.ttl`,
`processing_summary.json` and the table are written there. The summary is
rewritten whole (success counts, failure list), keeping only an existing
`version_info`, also when the table write refuses; that refusal is recorded as
the `failure_reason`.

The table and `nidm.ttl` agree on structure *names*. They do not agree on
numbers under `fusion`: the `ants:structure_id` values in `ants_cde.ttl` are
FreeSurfer aseg numbers for every subcortical structure (brain stem 16,
hippocampi 17/53) even when the `dseg` index is the Neuromorphometrics one
(35, 48/47). Join the table to the NIDM on the name, never on the number.

`SpatialReference` is the BIDS URI of the T1w (`bids:raw:<path>`), as in
`Sources`. BIDS resolves a named dataset like `raw` through `DatasetLinks` in
`dataset_description.json`, so standalone runs write
`"DatasetLinks": {"raw": "<path from the output directory to the BIDS input>"}`
there (for example `../bids`; a relative path, so no local path is recorded). Under
BABS the derivative root's `dataset_description.json` is not part of the
per-subject zip, so a delivered subject carries the URI without the link.
`BIDSVersion` stays 1.8.0.

The mapping between the two is in
`src/antspy/label_vocabulary.py`.

## Validation harnesses

`scripts/` carries the GPU test tiers for the FireANTs registration engine:

- `scripts/diag_babs_scratch.sbatch <sif> <bids> <out> <participant> [<session>] [<nidm_dir>]`
  -- one subject or session with the container flags BABS uses
  (`--writable-tmpfs`, nothing bound over `/work`). Checks the outputs, the
  recorded input file and, with a NIDM dir, that the input NIDM was found.
- `scripts/check_label_volume_plausibility.py <output_dir>` -- flags any
  structure whose volume is far outside its range in the 20 atlases.
- `scripts/tier2_smoke.sbatch <sif> <bids> <out> <participant>` -- one subject
  through both methods on a GPU node, asserting the per-subject layout plus
  `nidm.ttl` and `ants_cde.ttl`.
- `scripts/diag_jlf_leave_one_out.sbatch <sif> <out>` -- the accuracy gate.
  Each of the 20 OASIS-TRT-20 atlases is held out in turn, the other 19 are
  registered to it and fused, and the result is scored against its manual
  labels. `scripts/diag_jlf_leave_one_out_summary.py <out> --gate` then
  requires every fold to reach a Dice floor in each structure group.
- `scripts/freesurfer_agreement.py <app_out> --subject <id>` -- report only:
  Dice and volume ratio of the delivered dseg against FreeSurfer's
  `aparc.DKTatlas+aseg`, and BVOL against FreeSurfer's BrainSegVol. FreeSurfer
  uses a different protocol, so this is a check on real scans, not a pass
  criterion.

## NIDM Outputs

`nidm.ttl` is the subject's input NIDM file (when one was found) with this
app's measures added: one volume per labelled structure, plus `BVOL` and
`LABELVOL`. Measure terms are defined in `ants_cde.ttl`, which ships next to it. The
conversion is done by the
[`ants_seg_to_nidm`](https://github.com/yibeichan/ants_seg_to_nidm) submodule.

The software that produced the measures is recorded as `prov:SoftwareAgent`s
associated with the stats activity, each with `rdfs:label`/`schema:name` and a
`schema:softwareVersion` string (the pattern PyNIDM 5 writes and queries).
Of PyNIDM 5's queries, `sparql_get_export_provenance` matches except for its
`prov:startedAtTime` clause (no start time is recorded, deliberately), and
`sparql_get_derivative_software` does not match, because the stats entity is a
`nidm:ANTSStatsCollection`, not a `nidm:Derivative`. Only the ANTs agent has
the analysis-software role in a qualified association.

| Agent | Version |
|---|---|
| `ANTs` (the `nidm:ANTS` agent) | the ANTs binaries that run brain extraction (`antsBrainExtraction.sh`), parsed from `antsRegistration --version` |
| `ANTsPy` | the `antspyx` package: image reading and writing and N4 bias correction under both methods, and the joint label fusion under `--method fusion` |
| `FireANTs` | the registration engine (package metadata) |
| `ants-nidm_bidsapp` | this app |

A version that cannot be determined (no binary on the path, unparsable output,
package not installed) is left out. The same values are written under
`version_info` in `processing_summary.json`.

With `--skip-ants` the segmentation was made by an earlier run, so the current
versions are not recorded: the versions come from the subject's existing
`processing_summary.json`, and if there is none, no version is written,
including the app's. The summary written by that run keeps an existing
`version_info` as it was, and writes `version_info: {}` when there was none.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. 
[CONTRIBUTING.md](CONTRIBUTING.md) covers the code layout, the
ANTsPy/FireANTs boundary and how to test a change.

## Part of SIMPLE2

This app is one of three NIDM BIDS Apps run over the SIMPLE2 study datasets (ABIDE, ABIDE II and ADHD-200), together with [freesurfer-nidm_bidsapp](https://github.com/ReproNim/freesurfer-nidm_bidsapp) and [mriqc-nidm_bidsapp](https://github.com/ReproNim/mriqc-nidm_bidsapp). Each app reads a subject's existing NIDM record and adds its own results to it. Those input records are built by [simple2_bids2nidm](https://github.com/sensein/simple2_bids2nidm), and the input records and the PyNIDM in the app's image must share a PyNIDM major version. To run the app over many subjects on a SLURM cluster, use [simple2_bidsapp_babs](https://github.com/ReproNim/simple2_bidsapp_babs), which holds the BABS wrappers for all three apps. Its README section [The SIMPLE2 repositories](https://github.com/ReproNim/simple2_bidsapp_babs#the-simple2-repositories) describes how the repositories fit together and how the wrappers check the PyNIDM version.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this BIDS App in your research, please cite:

```
ANTs NIDM BIDS App. ReproNim. https://github.com/ReproNim/ants-nidm_bidsapp
```
