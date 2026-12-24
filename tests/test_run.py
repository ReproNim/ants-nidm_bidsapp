import os
import tempfile
import shutil
import unittest
import logging
from unittest.mock import patch, MagicMock, PropertyMock, ANY
import sys
from pathlib import Path
import json
import numpy as np

# Add the project root to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)


# Mock the external dependencies
mock_ants = MagicMock()

# Configure ANTs mock
def mock_image_read(*args, **kwargs):
    mock_img = MagicMock()
    mock_img.numpy.return_value = np.zeros((10, 10, 10))
    mock_img.spacing = [1.0, 1.0, 1.0]
    mock_img.__gt__ = lambda self, other: np.ones((10, 10, 10), dtype=bool)
    mock_img.__mul__ = lambda self, other: mock_img
    return mock_img

def mock_n4_correction(*args, **kwargs):
    mock_img = MagicMock()
    mock_img.numpy.return_value = np.zeros((10, 10, 10))
    mock_img.spacing = [1.0, 1.0, 1.0]
    mock_img.__gt__ = lambda self, other: np.ones((10, 10, 10), dtype=bool)
    mock_img.__mul__ = lambda self, other: mock_img
    return mock_img

def mock_registration(*args, **kwargs):
    return {
        'warpedmovout': mock_image_read(),
        'fwdtransforms': ['transform1', 'transform2'],
        'invtransforms': ['transform3', 'transform4']
    }

def mock_apply_transforms(*args, **kwargs):
    return mock_image_read()

def mock_get_mask(*args, **kwargs):
    return mock_image_read()

mock_ants.image_read = mock_image_read
mock_ants.n4_bias_field_correction = mock_n4_correction
mock_ants.registration = mock_registration
mock_ants.apply_transforms = mock_apply_transforms
mock_ants.get_mask = mock_get_mask
mock_ants.joint_label_fusion.return_value = {
    'segmentation': mock_image_read(),
    'intensity': mock_image_read(),
    'probabilityimages': [mock_image_read() for _ in range(3)],
    'segmentation_numbers': [1, 2, 3]
}

# Mock BIDSLayout
mock_layout = MagicMock()
mock_layout.get_subjects.return_value = ['01']
mock_layout.get_sessions.return_value = ['01']

# Mock bids module
mock_bids = MagicMock()
mock_bids.BIDSLayout = MagicMock(return_value=mock_layout)

# Configure the mocks
sys.modules['ants'] = mock_ants
sys.modules['numpy'] = np
sys.modules['nibabel'] = MagicMock()
sys.modules['bids'] = mock_bids

# Import after mocking
from src.antspy.inputs import AnatChoice
from src.run import (process_participant, process_session, main, nidm_conversion,
                     create_dataset_description, subject_output_dir,
                     find_nidm_input_file, save_processing_summary,
                     BIDS_VERSION, APP_VERSION, CONVERTER_BOOTSTRAP, CONVERTER_MODULE)

class TestRun(unittest.TestCase):
    """Test cases for the run module"""

    def setUp(self):
        """Set up test fixtures before each test"""
        self.temp_dir = tempfile.mkdtemp()
        self.bids_dir = os.path.join(self.temp_dir, "bids")
        self.output_dir = os.path.join(self.temp_dir, "output")
        
        # Create directories
        os.makedirs(self.bids_dir)
        os.makedirs(self.output_dir)
        
        # Create a simple BIDS structure
        self.create_bids_structure()
        
        # Set up logger
        self.logger = logging.getLogger('test_logger')
        self.logger.setLevel(logging.INFO)
    
    def tearDown(self):
        """Clean up test fixtures after each test"""
        shutil.rmtree(self.temp_dir)
    
    def create_bids_structure(self):
        """Create a minimal BIDS directory structure for testing"""
        # Create dataset_description.json
        os.makedirs(os.path.join(self.bids_dir, "sub-01", "anat"))
        with open(os.path.join(self.bids_dir, "dataset_description.json"), "w") as f:
            f.write('{"Name": "Test Dataset", "BIDSVersion": "1.7.0"}')
        
        # Create a dummy T1w file
        with open(os.path.join(self.bids_dir, "sub-01", "anat", 
                              "sub-01_T1w.nii.gz"), "w") as f:
            f.write("dummy data")

    def create_derivatives_structure(self):
        """Create a minimal derivatives structure for testing NIDM conversion.

        Per-subject layout: the derivative root *is* output_dir, and everything
        for a subject lives under output_dir/sub-<id>/[ses-<x>/].
        """
        derivatives_dir = self.output_dir
        subject_dir = os.path.join(derivatives_dir, "sub-01", "ses-01")
        anat_dir = os.path.join(subject_dir, "anat")
        stats_dir = os.path.join(subject_dir, "stats")

        os.makedirs(anat_dir, exist_ok=True)
        os.makedirs(stats_dir, exist_ok=True)

        # Create required files with subject/session prefix
        seg_file = os.path.join(anat_dir, "sub-01_ses-01_space-orig_dseg.nii.gz")
        labelstats_file = os.path.join(stats_dir, "sub-01_ses-01_antslabelstats.csv")
        brainvols_file = os.path.join(stats_dir, "sub-01_ses-01_antsbrainvols.csv")
        
        # Write dummy content
        with open(seg_file, 'wb') as f:
            f.write(b'dummy segmentation')  # Write as binary
        
        with open(labelstats_file, 'w') as f:
            f.write("Label,Volume\n1,1000.0\n2,2000.0\n")
        
        with open(brainvols_file, 'w') as f:
            f.write("Name,Value\nBVOL,3000.0\nCSFVOL,1000.0\nGMVOL,1000.0\nWMVOL,1000.0\n")
        
        return derivatives_dir

    def test_nidm_conversion(self):
        """Test NIDM conversion with proper file structure"""
        # Create derivatives structure
        derivatives_dir = self.create_derivatives_structure()
        subject_dir = os.path.join(derivatives_dir, "sub-01", "ses-01")
        
        # Run NIDM conversion
        with patch('subprocess.run') as mock_run:
            # Configure mock to return success
            mock_process = MagicMock()
            mock_process.returncode = 0
            mock_process.stdout = "Success"
            mock_process.stderr = ""
            mock_run.return_value = mock_process
            
            # subprocess is mocked, so create the file the real converter would
            def write_nidm(*a, **kw):
                with open(os.path.join(subject_dir, "nidm.ttl"), "w") as f:
                    f.write("@prefix nidm: <http://purl.org/nidash/nidm#> .\n")
                return mock_process
            mock_run.side_effect = write_nidm

            result = nidm_conversion(
                self.logger,
                derivatives_dir,
                "01",
                bids_session="01",  # Pass session to match test file structure
                verbose=True
            )

            # Check results
            self.assertTrue(result)
            # NIDM lands in the subject's own directory, named nidm.ttl
            self.assertTrue(os.path.exists(os.path.join(subject_dir, "nidm.ttl")))
            
            # Verify subprocess call
            mock_run.assert_called_once()
            cmd_args = mock_run.call_args[0][0]
            
            # Verify all paths in command are strings
            self.assertTrue(all(isinstance(arg, str) for arg in cmd_args))
            
            # Verify required arguments are present
            self.assertIn("-f", cmd_args)
            self.assertIn("-subjid", cmd_args)
            # TTL format is default, so -j flag should NOT be present
            self.assertNotIn("-j", cmd_args)
            # ants_seg_to_nidm has no -session option; passing it would abort
            self.assertNotIn("-session", cmd_args)
            # Output is the per-subject nidm.ttl
            self.assertEqual(cmd_args[cmd_args.index("-o") + 1],
                             os.path.abspath(os.path.join(subject_dir, "nidm.ttl")))
            
            # Verify file paths exist
            paths_str = [arg for arg in cmd_args if ".csv" in arg or ".nii.gz" in arg][0]
            paths = paths_str.split(",")
            self.assertEqual(len(paths), 3)  # Should have 3 paths
            for path in paths:
                self.assertTrue(os.path.exists(path))

    def _run_conversion_capturing_cmd(self, method):
        """Run nidm_conversion with subprocess mocked and return the argv it built."""
        derivatives_dir = self.create_derivatives_structure()
        subject_dir = os.path.join(derivatives_dir, "sub-01", "ses-01")
        with patch('subprocess.run') as mock_run:
            mock_process = MagicMock()
            mock_process.returncode = 0
            mock_process.stdout = "Success"
            mock_process.stderr = ""

            def write_nidm(*a, **kw):
                with open(os.path.join(subject_dir, "nidm.ttl"), "w") as f:
                    f.write("@prefix nidm: <http://purl.org/nidash/nidm#> .\n")
                return mock_process
            mock_run.side_effect = write_nidm

            result = nidm_conversion(
                self.logger, derivatives_dir, "01",
                bids_session="01", verbose=False, method=method,
            )
        self.assertTrue(result)
        mock_run.assert_called_once()
        return mock_run.call_args[0][0]

    def test_fusion_is_named_with_the_neuromorphometrics_protocol(self):
        """fusion votes over the OASIS-TRT-20 DKT31_CMA atlases, whose
        subcortical ids are Neuromorphometrics/BrainCOLOR. Naming them with the
        FreeSurfer table is what put Left-Porg and Right-undetermined in
        delivered NIDM, and reported the right thalamus as
        Right-Substancia-Nigra."""
        cmd = self._run_conversion_capturing_cmd("fusion")
        self.assertIn("--label-protocol", cmd)
        self.assertEqual(cmd[cmd.index("--label-protocol") + 1], "neuromorphometrics")

    def test_quick_is_named_with_the_freesurfer_protocol(self):
        """quick warps a template map already numbered in FreeSurfer aseg ids."""
        cmd = self._run_conversion_capturing_cmd("quick")
        self.assertIn("--label-protocol", cmd)
        self.assertEqual(cmd[cmd.index("--label-protocol") + 1], "freesurfer")

    def test_unknown_method_falls_back_without_the_flag(self):
        """An unregistered method must not silently claim a protocol; it gets
        the converter's own FreeSurfer default and a warning."""
        cmd = self._run_conversion_capturing_cmd("some-future-method")
        self.assertNotIn("--label-protocol", cmd)

    CURRENT = {"_ants_binary_version": "2.5.4", "_ants_version": "0.6.1",
               "_fireants_version": "1.5.0"}

    def _patch_current_versions(self, **override):
        from contextlib import ExitStack
        stack = ExitStack()
        for name, value in {**self.CURRENT, **override}.items():
            stack.enter_context(patch(f'src.run.{name}', return_value=value))
        return stack

    def test_versions_reach_the_converter(self):
        """The delivered nidm.ttl must say which ANTs binaries, ANTsPy, FireANTs
        and app version produced the stats; the converter writes what it is passed."""
        from src.run import APP_VERSION
        with self._patch_current_versions():
            cmd = self._run_conversion_capturing_cmd("fusion")
        self.assertEqual(cmd[cmd.index("--ants-version") + 1], "2.5.4")
        pairs = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--software-version"]
        self.assertEqual(sorted(pairs), sorted([
            "ANTsPy=0.6.1", "FireANTs=1.5.0", f"ants-nidm_bidsapp={APP_VERSION}"]))

    def test_unknown_versions_are_not_passed(self):
        """get_version_info writes "unknown" to processing_summary.json; the
        NIDM gets no version rather than that placeholder."""
        with self._patch_current_versions(_ants_binary_version=None, _ants_version=None,
                                          _fireants_version=None):
            cmd = self._run_conversion_capturing_cmd("fusion")
        self.assertNotIn("--ants-version", cmd)
        pairs = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--software-version"]
        self.assertEqual(len(pairs), 1)
        self.assertTrue(pairs[0].startswith("ants-nidm_bidsapp="))

    def test_ants_version_is_read_from_antspy(self):
        from src.run import _ants_version
        with patch('src.run.ants') as fake_ants:
            fake_ants.__version__ = "1.2.3"
            self.assertEqual(_ants_version(), "1.2.3")

    def test_ants_binary_version_is_parsed_from_the_version_line(self):
        from src.run import _ants_binary_version
        out = MagicMock(stdout="ANTs Version: v2.5.4.post2-gabc123\nCompiled: Jan 1 2025\n", stderr="")
        with patch('src.run.shutil.which', return_value="/opt/ants-bin/antsRegistration"), \
             patch('src.run.subprocess.run', return_value=out):
            self.assertEqual(_ants_binary_version(), "2.5.4.post2-gabc123")

    def test_ants_binary_version_is_none_without_a_usable_binary(self):
        from src.run import _ants_binary_version
        garbage = MagicMock(stdout="usage: antsRegistration ...", stderr="")
        with patch('src.run.shutil.which', return_value=None):
            self.assertIsNone(_ants_binary_version())
        with patch('src.run.shutil.which', return_value="/x/antsRegistration"), \
             patch('src.run.subprocess.run', return_value=garbage):
            self.assertIsNone(_ants_binary_version())
        with patch('src.run.shutil.which', return_value="/x/antsRegistration"), \
             patch('src.run.subprocess.run', side_effect=OSError("boom")):
            self.assertIsNone(_ants_binary_version())

    def _process_participant_args(self, skip_ants, ants_input=None):
        from types import SimpleNamespace
        return SimpleNamespace(
            bids_dir=self.bids_dir, output_dir=self.output_dir, participant_label="01",
            session_label=None, modality="T1w", max_voxel_size=2.0, method="fusion",
            skip_nidm=False, skip_ants=skip_ants, ants_input=ants_input, num_threads=1,
            verbose=True, skip_bids_validation=True, nidm_input_dir=None, device="cuda",
            fireants_batch_size=5, label_interpolation="genericlabel")

    def _run_process_participant(self, args):
        with patch('src.run.ANTsSegmentation'), \
             patch('src.run.nidm_conversion', return_value=True) as mock_nidm, \
             patch('bids.BIDSLayout') as MockBIDSLayout:
            layout = MagicMock()
            layout.get_subjects.return_value = ['01']
            layout.get.return_value = []
            MockBIDSLayout.return_value = layout
            self.assertEqual(process_participant(args, self.logger), 0)
        return mock_nidm.call_args.kwargs

    def test_process_participant_passes_this_runs_versions_to_the_converter(self):
        from src.run import APP_VERSION, converter_version_options
        with self._patch_current_versions():
            kwargs = self._run_process_participant(self._process_participant_args(False))
        self.assertIsNotNone(kwargs["version_info"])
        self.assertEqual(kwargs["version_info"]["ants-binaries"]["version"], "2.5.4")
        self.assertIn("--ants-version", converter_version_options(kwargs["version_info"]))

    def test_skip_ants_passes_the_recorded_versions_not_the_current_ones(self):
        """The existing segmentation was made by earlier software; stamping the
        current versions on it would be a false statement."""
        from src.run import converter_version_options
        existing = os.path.join(self.temp_dir, "existing_derivatives")
        subject_dir = os.path.join(existing, "sub-01")
        os.makedirs(subject_dir)
        recorded = {"ants-nidm": {"version": "0.2.0"}, "ants": {"version": "0.5.0"},
                    "ants-binaries": {"version": "2.4.0"}, "fireants": {"version": "unknown"}}
        with open(os.path.join(subject_dir, "processing_summary.json"), "w") as f:
            json.dump({"version_info": recorded}, f)
        with self._patch_current_versions():
            kwargs = self._run_process_participant(
                self._process_participant_args(True, existing))
        self.assertEqual(kwargs["version_info"], recorded)
        options = converter_version_options(kwargs["version_info"])
        self.assertEqual(options, ["--ants-version", "2.4.0", "--software-version",
                                   "ANTsPy=0.5.0", "--software-version",
                                   "ants-nidm_bidsapp=0.2.0"])
        # the summary keeps the earlier run's versions too
        with open(os.path.join(subject_dir, "processing_summary.json")) as f:
            self.assertEqual(json.load(f)["version_info"], recorded)

    def test_skip_ants_without_a_recorded_summary_passes_no_versions(self):
        from src.run import converter_version_options
        existing = os.path.join(self.temp_dir, "existing_derivatives")
        os.makedirs(existing)
        with self._patch_current_versions():
            kwargs = self._run_process_participant(
                self._process_participant_args(True, existing))
        self.assertEqual(kwargs["version_info"], {})
        self.assertEqual(converter_version_options(kwargs["version_info"]), [])

    def _run_process_session(self, skip_ants, ants_input=None):
        args = self._process_participant_args(skip_ants, ants_input)
        args.session_label = "01"
        with patch('src.run.ANTsSegmentation'), \
             patch('src.run.nidm_conversion', return_value=True) as mock_nidm, \
             patch('bids.BIDSLayout') as MockBIDSLayout:
            layout = MagicMock()
            layout.get_subjects.return_value = ['01']
            layout.get_sessions.return_value = ['01']
            layout.get.return_value = []
            MockBIDSLayout.return_value = layout
            self.assertEqual(process_session(args, self.logger), 0)
        return mock_nidm.call_args.kwargs

    def test_session_skip_ants_passes_the_recorded_versions_not_the_current_ones(self):
        from src.run import converter_version_options
        existing = os.path.join(self.temp_dir, "existing_derivatives")
        session_dir = os.path.join(existing, "sub-01", "ses-01")
        os.makedirs(session_dir)
        recorded = {"ants-nidm": {"version": "0.2.0"}, "ants": {"version": "0.5.0"},
                    "ants-binaries": {"version": "2.4.0"}}
        with open(os.path.join(session_dir, "processing_summary.json"), "w") as f:
            json.dump({"version_info": recorded}, f)
        with self._patch_current_versions():
            kwargs = self._run_process_session(True, existing)
        self.assertEqual(kwargs["version_info"], recorded)
        self.assertNotIn("1.5.0", " ".join(converter_version_options(kwargs["version_info"])))
        with open(os.path.join(session_dir, "processing_summary.json")) as f:
            self.assertEqual(json.load(f)["version_info"], recorded)

    def test_session_skip_ants_without_a_recorded_summary_passes_no_versions(self):
        from src.run import converter_version_options
        existing = os.path.join(self.temp_dir, "existing_derivatives")
        os.makedirs(existing)
        with self._patch_current_versions():
            kwargs = self._run_process_session(True, existing)
        self.assertEqual(kwargs["version_info"], {})
        self.assertEqual(converter_version_options(kwargs["version_info"]), [])

    def test_every_cli_method_has_a_protocol(self):
        """A new --method choice that nobody maps here would be named with the
        wrong table by default, silently."""
        from src.run import LABEL_PROTOCOL_BY_METHOD, parse_arguments
        import argparse as _argparse

        # Read the --method choices off the real parser rather than restating
        # them, so adding a method without registering its protocol fails here.
        holder = {}
        real_add = _argparse.ArgumentParser.add_argument

        def capture(parser_self, *a, **kw):
            if "--method" in a and "choices" in kw:
                holder["choices"] = set(kw["choices"])
            return real_add(parser_self, *a, **kw)

        argv = sys.argv
        sys.argv = ["ants-nidm", "bids", "out", "participant"]
        try:
            with patch.object(_argparse.ArgumentParser, "add_argument", capture):
                try:
                    parse_arguments()
                except SystemExit:
                    pass
        finally:
            sys.argv = argv

        self.assertTrue(holder.get("choices"), "could not read --method choices")
        self.assertEqual(set(LABEL_PROTOCOL_BY_METHOD), holder["choices"])

    def _run_conversion(self, returncode=0, stderr="", stdout="", **kwargs):
        """Run nidm_conversion with the converter mocked; return (result, argv, log)."""
        derivatives_dir = self.create_derivatives_structure()
        subject_dir = os.path.join(derivatives_dir, "sub-01", "ses-01")
        with patch('subprocess.run') as mock_run:
            mock_process = MagicMock()
            mock_process.returncode = returncode
            mock_process.stdout = stdout
            mock_process.stderr = stderr

            def convert(*a, **kw):
                if returncode == 0:
                    with open(os.path.join(subject_dir, "nidm.ttl"), "w") as f:
                        f.write("@prefix nidm: <http://purl.org/nidash/nidm#> .\n")
                return mock_process
            mock_run.side_effect = convert

            with self.assertLogs(self.logger, level="INFO") as log:
                result = nidm_conversion(self.logger, derivatives_dir, "01",
                                         bids_session="01", method="fusion", **kwargs)
        mock_run.assert_called_once()
        return result, mock_run.call_args[0][0], log.output

    def _input_nidm(self):
        path = os.path.join(self.temp_dir, "input_nidm.ttl")
        with open(path, "w") as f:
            f.write("@prefix nidm: <http://purl.org/nidash/nidm#> .\n")
        return path

    def test_converter_is_told_which_t1w_was_segmented(self):
        """With an input NIDM the converter links the stats to the acquisition
        whose file name is the T1w the app segmented; with several anatomical
        acquisitions and no name it links none."""
        t1w = Path(self.bids_dir) / "sub-01" / "ses-01" / "anat" / "sub-01_ses-01_run-2_T1w.nii.gz"
        result, cmd, _ = self._run_conversion(nidm_input_file=self._input_nidm(),
                                              input_file=t1w)
        self.assertTrue(result)
        self.assertIn("-acq_filename", cmd)
        self.assertEqual(cmd[cmd.index("-acq_filename") + 1], "sub-01_ses-01_run-2_T1w.nii.gz")
        self.assertIn("--nidm", cmd)

    def _odd_paths(self):
        """An input NIDM and a T1w whose paths hold spaces, quotes and '#'."""
        odd_dir = Path(self.temp_dir) / "in put's \"dir\" #2"
        odd_dir.mkdir()
        nidm = odd_dir / "nidm input.ttl"
        nidm.write_text("@prefix nidm: <http://purl.org/nidash/nidm#> .\n")
        t1w = odd_dir / "sub-01_ses-01_T1w (copy).nii.gz"
        return nidm, t1w

    def _logged_command(self, log):
        lines = [line.split("Running command: ", 1)[1] for line in log
                 if "Running command: " in line]
        self.assertEqual(len(lines), 1, log)
        return lines[0]

    def test_logged_command_splits_back_into_the_exact_argv(self):
        """The log line is the argv shell-quoted: the -c bootstrap and paths
        with spaces, quotes and '#' survive a shlex round trip."""
        import shlex
        nidm, t1w = self._odd_paths()
        result, cmd, log = self._run_conversion(nidm_input_file=str(nidm), input_file=t1w)
        self.assertTrue(result)
        self.assertEqual(shlex.split(self._logged_command(log)), cmd)

    def _replay_helper(self):
        import importlib.util
        path = Path(project_root) / "scripts" / "replay_nidm_from_log.py"
        spec = importlib.util.spec_from_file_location("replay_nidm_from_log", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_replay_helper_recovers_the_converter_argv_from_the_log(self):
        """scripts/replay_nidm_from_log.py reads the -c form the app logs:
        the converter module and exactly the arguments after the bootstrap."""
        replay = self._replay_helper()
        nidm, t1w = self._odd_paths()
        _, cmd, log = self._run_conversion(nidm_input_file=str(nidm), input_file=t1w)
        log_file = Path(self.temp_dir) / "ants.log"
        log_file.write_text("\n".join(log) + "\n")
        entries = replay._parse_log(log_file)
        self.assertEqual(len(entries), 1)
        module, args = replay._split_command(entries[0]["command"])
        self.assertEqual(module, CONVERTER_MODULE)
        self.assertEqual(args, cmd[3:])

    def test_replay_helper_refuses_c_code_that_is_not_the_converter(self):
        replay = self._replay_helper()
        with self.assertRaises(ValueError):
            replay._split_command("python3 -c 'print(1)' -f a,b,c")
        # Logs from before 0.2.3 used -m.
        self.assertEqual(
            replay._split_command("python -m ants_seg_to_nidm.ants_seg_to_nidm -f 'a b,c' -o x"),
            ("ants_seg_to_nidm.ants_seg_to_nidm", ["-f", "a b,c", "-o", "x"]))

    def test_no_acq_filename_without_an_input_nidm(self):
        """The converter rejects -acq_filename without -n: there is no
        acquisition to link."""
        t1w = Path(self.bids_dir) / "sub-01" / "anat" / "sub-01_T1w.nii.gz"
        result, cmd, _ = self._run_conversion(input_file=t1w)
        self.assertTrue(result)
        self.assertNotIn("-acq_filename", cmd)

    def test_no_acq_filename_without_a_known_input(self):
        result, cmd, _ = self._run_conversion(nidm_input_file=self._input_nidm())
        self.assertTrue(result)
        self.assertNotIn("-acq_filename", cmd)

    def test_converter_failure_fails_the_conversion_with_its_stderr_logged(self):
        message = "ERROR: Subject ID sub-01 was not found in the input NIDM, which has subject IDs: 02"
        result, _, log = self._run_conversion(returncode=1, stderr=message,
                                              nidm_input_file=self._input_nidm())
        self.assertFalse(result)
        self.assertTrue(any(line.startswith("ERROR:") and message in line for line in log), log)

    def test_converter_stderr_on_success_is_logged_as_warnings(self):
        """A successful ants_seg_to_nidm run reports reduced provenance (stats
        not linked to an acquisition, a new subject agent) only on stderr."""
        stderr = ("/x/ants_seg_to_nidm.py:190: UserWarning: 0 anatomical AcquisitionObjects with "
                  "file name sub-01_T1w.nii.gz found for subject sub-01; the stats are not linked\n"
                  "  warnings.warn(\n"
                  "\n"
                  "The input NIDM has no subject agents; adding a new agent for sub-01 (--forcenidm)\n")
        result, _, log = self._run_conversion(stderr=stderr, nidm_input_file=self._input_nidm())
        self.assertTrue(result)
        warnings = [line for line in log if line.startswith("WARNING:")]
        self.assertEqual(warnings, [
            "WARNING:test_logger:ants_seg_to_nidm: /x/ants_seg_to_nidm.py:190: UserWarning: 0 anatomical "
            "AcquisitionObjects with file name sub-01_T1w.nii.gz found for subject sub-01; the stats are not linked",
            "WARNING:test_logger:ants_seg_to_nidm: warnings.warn(",
            "WARNING:test_logger:ants_seg_to_nidm: The input NIDM has no subject agents; adding a new "
            "agent for sub-01 (--forcenidm)",
        ])

    def test_converter_success_without_stderr_logs_no_warning(self):
        result, _, log = self._run_conversion(nidm_input_file=self._input_nidm())
        self.assertTrue(result)
        self.assertEqual([line for line in log if line.startswith("WARNING:")], [])

    def test_converter_failure_logs_its_stdout(self):
        result, _, log = self._run_conversion(returncode=1, stderr="error: boom",
                                              stdout="Reading stats files\n",
                                              nidm_input_file=self._input_nidm())
        self.assertFalse(result)
        self.assertTrue(any(line.startswith("ERROR:") and "Reading stats files" in line
                            for line in log), log)

    def test_converter_bootstrap_ignores_a_converter_in_the_working_directory(self):
        """The conversion runs as `python -c`, which puts the working directory
        first on sys.path, and an empty PYTHONPATH component is read as the
        working directory too. A converter checkout there must not replace the
        installed converter that the NIDM input check validated."""
        import subprocess
        try:
            import ants_seg_to_nidm.ants_seg_to_nidm  # noqa: F401
        except ImportError:
            if os.environ.get("CI"):
                self.fail("CI must install the converter (src/ants_seg_to_nidm)")
            self.skipTest("ants_seg_to_nidm not installed")

        with tempfile.TemporaryDirectory() as cwd:
            marker = Path(cwd) / "shadow-converter-ran"
            shadow = Path(cwd) / "ants_seg_to_nidm"
            shadow.mkdir()
            (shadow / "__init__.py").write_text("")
            (shadow / "ants_seg_to_nidm.py").write_text(
                f"def main():\n    open({str(marker)!r}, 'w').close()\n    return 0\n")

            def run(code, pythonpath=None):
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
                if pythonpath is not None:
                    env["PYTHONPATH"] = pythonpath
                return subprocess.run([sys.executable, "-c", code, "-h"], cwd=cwd, env=env,
                                      capture_output=True, text=True, timeout=300)

            # Positive control: without the sys.path filter the checkout wins.
            unfiltered = f"import sys; from {CONVERTER_MODULE} import main; sys.exit(main())"
            result = run(unfiltered)
            self.assertTrue(marker.exists(), (result.stdout, result.stderr))
            marker.unlink()

            inherited = os.environ.get("PYTHONPATH", "")
            for pythonpath in (None, ":" + inherited, inherited + ":"):
                with self.subTest(pythonpath=pythonpath):
                    result = run(CONVERTER_BOOTSTRAP, pythonpath)
                    self.assertFalse(marker.exists(), "the working directory's converter ran")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("usage: ants_seg_to_nidm", result.stdout)

        # A working directory removed after the app started: os.getcwd()
        # raises in the converter's interpreter, which must still start.
        with tempfile.TemporaryDirectory() as parent:
            gone = Path(parent) / "gone"
            gone.mkdir()
            result = subprocess.run(
                ["sh", "-c", 'cd "$1" && rmdir "$1" && shift && exec "$@"', "sh", str(gone),
                 sys.executable, "-c", CONVERTER_BOOTSTRAP, "-h"],
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                capture_output=True, text=True, timeout=300)
            self.assertFalse(gone.exists())
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("usage: ants_seg_to_nidm", result.stdout)

    def _parse_with_checked_out_converter(self, **kwargs):
        """Build the converter argv exactly as nidm_conversion does, then hand
        it to the argument parser of the converter checked out at
        src/ants_seg_to_nidm. Return the converter's parsed namespace.

        Not mocked on the converter side: an option the pinned converter does
        not accept makes its own parser exit 2, which fails the test."""
        import importlib
        import argparse as _argparse

        checkout = Path(project_root) / "src" / "ants_seg_to_nidm"
        script = checkout / "ants_seg_to_nidm" / "ants_seg_to_nidm.py"
        if not script.is_file():
            if os.environ.get("CI"):
                self.fail(f"{script} missing: CI must check out the submodule")
            self.skipTest("ants_seg_to_nidm submodule not checked out")

        derivatives_dir = self.create_derivatives_structure()
        with patch('subprocess.run') as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            nidm_conversion(self.logger, derivatives_dir, "01",
                            bids_session="01", method="fusion", **kwargs)
        mock_run.assert_called_once()
        cmd = mock_run.call_args[0][0]
        self.assertEqual(cmd[:3], [sys.executable, "-c", CONVERTER_BOOTSTRAP])

        saved_path = list(sys.path)
        saved_modules = {name: mod for name, mod in sys.modules.items()
                         if name == "ants_seg_to_nidm" or name.startswith("ants_seg_to_nidm.")}
        for name in saved_modules:
            del sys.modules[name]
        sys.path.insert(0, str(checkout))
        try:
            converter = importlib.import_module(CONVERTER_MODULE)
            self.assertTrue(
                Path(converter.__file__).resolve().is_relative_to(checkout.resolve()),
                f"imported {converter.__file__}, not the checked-out converter")

            parsed = {}
            real_parse_args = _argparse.ArgumentParser.parse_args

            def parse_args(parser_self, args=None, namespace=None):
                parsed["args"] = real_parse_args(parser_self, args, namespace)
                return parsed["args"]

            class ArgumentsAccepted(Exception):
                pass

            def stop(*a, **kw):
                # main() calls url_validator on -f right after its own checks
                # of the parsed arguments; stop there, before any conversion.
                raise ArgumentsAccepted()

            with patch.object(_argparse.ArgumentParser, "parse_args", parse_args), \
                 patch.object(converter, "url_validator", stop), \
                 patch.object(sys, "argv", ["ants_seg_to_nidm.py", *cmd[3:]]):
                try:
                    converter.main()
                except ArgumentsAccepted:
                    pass
                except SystemExit as exc:
                    self.fail(f"the checked-out converter rejected the app's argv "
                              f"(exit {exc.code}): {cmd[3:]}")
                else:
                    self.fail("converter main() returned without reaching its input checks")
            return parsed["args"]
        finally:
            sys.path[:] = saved_path
            for name in [n for n in sys.modules
                         if n == "ants_seg_to_nidm" or n.startswith("ants_seg_to_nidm.")]:
                del sys.modules[name]
            sys.modules.update(saved_modules)

    def test_checked_out_converter_accepts_the_argv_with_an_input_nidm(self):
        t1w = Path(self.bids_dir) / "sub-01" / "ses-01" / "anat" / "sub-01_ses-01_T1w.nii.gz"
        args = self._parse_with_checked_out_converter(nidm_input_file=self._input_nidm(),
                                                      input_file=t1w)
        self.assertEqual(args.acq_filename, ["sub-01_ses-01_T1w.nii.gz"])
        self.assertTrue(args.forcenidm)
        self.assertEqual(args.label_protocol, "neuromorphometrics")

    def test_checked_out_converter_accepts_the_argv_without_an_input_nidm(self):
        args = self._parse_with_checked_out_converter()
        self.assertIsNone(args.nidm_file)
        self.assertEqual(args.subjid, "sub-01")

    def test_successful_conversion_logs_no_runtime_warning(self):
        """Unmocked: the checked-out converter converts the example stats it
        ships. Run as `python -m ants_seg_to_nidm.ants_seg_to_nidm`, runpy
        warned on every run that the module was already in sys.modules (the
        package __init__ imports it), and the app relayed that as two WARNING
        lines in every subject's log."""
        examples = Path(project_root) / "src" / "ants_seg_to_nidm" / "examples"
        if not (examples / "antslabelstats.csv").is_file():
            if os.environ.get("CI"):
                self.fail(f"{examples} missing: CI must check out the submodule")
            self.skipTest("ants_seg_to_nidm submodule not checked out")
        subject_dir = Path(self.output_dir) / "sub-01"
        (subject_dir / "anat").mkdir(parents=True)
        (subject_dir / "stats").mkdir()
        shutil.copy(examples / "antslabelstats.csv", subject_dir / "stats" / "sub-01_antslabelstats.csv")
        # BVOL and LABELVOL only: an id the CDE table lacks would be added to
        # the converter's tracked mapping_data.
        (subject_dir / "stats" / "sub-01_antsbrainvols.csv").write_text("BVOL,LABELVOL\n1666780,1200000\n")
        shutil.copy(examples / "antsBrainSegmentation.nii.gz",
                    subject_dir / "anat" / "sub-01_space-orig_dseg.nii.gz")

        with self.assertLogs(self.logger, level="INFO") as logs:
            ok = nidm_conversion(self.logger, self.output_dir, "01", method="quick")
        warnings = [r.getMessage() for r in logs.records if r.levelno >= logging.WARNING]
        self.assertTrue(ok, warnings)
        self.assertTrue((subject_dir / "nidm.ttl").is_file())
        self.assertEqual([w for w in warnings if "RuntimeWarning" in w or "sys.modules" in w], [])

    def test_nidm_conversion_missing_files(self):
        """Test NIDM conversion with missing required files"""
        derivatives_dir = self.output_dir

        result = nidm_conversion(
            self.logger,
            derivatives_dir,
            "01",
            verbose=True
        )
        
        self.assertFalse(result)

    def test_process_participant(self):
        """Test participant level processing with NIDM conversion"""
        class Args:
            def __init__(self, test_instance):
                self.bids_dir = test_instance.bids_dir
                self.output_dir = test_instance.output_dir
                self.participant_label = "01"
                self.session_label = None
                self.modality = "T1w"
                self.max_voxel_size = 2.0
                self.method = "quick"
                self.skip_nidm = False
                self.skip_ants = False
                self.num_threads = 1
                self.verbose = True
                self.skip_bids_validation = True
                self.nidm_input_dir = None
                self.device = "cuda"
                self.fireants_batch_size = 0
                self.label_interpolation = "genericlabel"
        
        args = Args(self)
        
        # Create a real numpy array for testing
        test_array = np.zeros((10, 10, 10))
        test_array[5:8, 5:8, 5:8] = 1  # Create some non-zero values
        
        # Create mock segmentation results
        mock_seg = MagicMock()
        mock_seg.numpy.return_value = test_array
        mock_seg.spacing = [1.0, 1.0, 1.0]
        
        mock_prob = MagicMock()
        mock_prob.numpy.return_value = test_array
        mock_prob.spacing = [1.0, 1.0, 1.0]
        
        segmentation_results = {
            'segmentation': mock_seg,
            'probabilityimages': [mock_prob, mock_prob, mock_prob],
            'BrainSegmentationN4': mock_seg,
            'BrainExtractionMask': mock_seg
        }
        
        with patch('src.run.ANTsSegmentation') as MockSegmenter, \
             patch('src.run.nidm_conversion') as mock_nidm, \
             patch('bids.BIDSLayout') as MockBIDSLayout:
            
            # Configure BIDSLayout mock
            mock_layout = MagicMock()
            mock_layout.get_subjects.return_value = ['01']
            MockBIDSLayout.return_value = mock_layout
            
            # Create and configure the mock segmenter instance
            mock_instance = MockSegmenter.return_value
            
            # Configure the run_subject method
            def mock_run_subject(subject_id, session_label=None, method='fusion', choice=None):
                # Create BIDS-compliant output directories with sub-*/[ses-*]/ structure
                # subject_id comes in as "sub-01", extract the label
                bids_subject = subject_id.replace('sub-', '') if subject_id.startswith('sub-') else subject_id
                seg_base = f"sub-{bids_subject}"
                subject_dir = os.path.join(self.output_dir, f'sub-{bids_subject}')
                if session_label:
                    subject_dir = os.path.join(subject_dir, f'ses-{session_label}')
                    seg_base += f"_ses-{session_label}"

                anat_dir = os.path.join(subject_dir, 'anat')
                stats_dir = os.path.join(subject_dir, 'stats')
                os.makedirs(anat_dir, exist_ok=True)
                os.makedirs(stats_dir, exist_ok=True)

                # Create dummy stats files with subject prefix
                with open(os.path.join(stats_dir, f'{seg_base}_antslabelstats.csv'), 'w') as f:
                    f.write("Label,Volume\n1,1000.0\n2,2000.0\n")
                with open(os.path.join(stats_dir, f'{seg_base}_antsbrainvols.csv'), 'w') as f:
                    f.write("Name,Value\nBVOL,3000.0\n")

                # Create dummy segmentation file
                with open(os.path.join(anat_dir, f"{seg_base}_space-orig_dseg.nii.gz"), 'w') as f:
                    f.write("dummy segmentation")

                return True
            
            mock_instance.run_subject.side_effect = mock_run_subject
            mock_instance.segment_image.return_value = segmentation_results
            
            # Configure NIDM mock
            mock_nidm.return_value = True
            
            # Run processing
            result = process_participant(args, self.logger)
            
            # Verify results
            self.assertEqual(result, 0)
            mock_instance.run_subject.assert_called_once()
            mock_nidm.assert_called_once()

    def test_participant_level_with_session_uses_session_pipeline(self):
        """BABS always passes the positional level `participant`, even for a
        session-wise project, and supplies the session as --session-label.
        Ignoring it would process a multi-session subject as one session."""
        args = MagicMock(session_label="ses-01")

        with patch("src.run.process_session", return_value=0) as mock_session:
            result = process_participant(args, self.logger)

        self.assertEqual(result, 0)
        mock_session.assert_called_once_with(args, self.logger)

    def test_process_participant_segmentation_failure_skips_nidm(self):
        """run_subject() returning False must not fall through to a NIDM
        conversion that would report success anyway -- exactly the
        exit-0-but-wrong shape this repo has been bitten by before (see
        memory: "a NIDM app can succeed and still be wrong"). Neither
        test_process_participant (happy path) nor
        test_processing_summary_records_failure (the summary writer in
        isolation, not this dispatch) previously covered this branch.
        """
        class Args:
            def __init__(self, test_instance):
                self.bids_dir = test_instance.bids_dir
                self.output_dir = test_instance.output_dir
                self.participant_label = "01"
                self.session_label = None
                self.modality = "T1w"
                self.max_voxel_size = 2.0
                self.method = "fusion"
                self.skip_nidm = False
                self.skip_ants = False
                self.ants_input = None
                self.num_threads = 1
                self.verbose = True
                self.skip_bids_validation = True
                self.nidm_input_dir = None
                self.device = "cuda"
                self.fireants_batch_size = 5
                self.label_interpolation = "genericlabel"

        args = Args(self)

        with patch('src.run.ANTsSegmentation') as MockSegmenter, \
             patch('src.run.nidm_conversion') as mock_nidm, \
             patch('bids.BIDSLayout') as MockBIDSLayout:
            mock_layout = MagicMock()
            mock_layout.get_subjects.return_value = ['01']
            MockBIDSLayout.return_value = mock_layout

            mock_instance = MockSegmenter.return_value
            mock_instance.run_subject.return_value = False
            mock_nidm.return_value = True

            result = process_participant(args, self.logger)

            self.assertEqual(result, 1)
            mock_instance.run_subject.assert_called_once()
            mock_nidm.assert_not_called()

    def _unfetched_nidm_args(self, session_label):
        """Args whose NIDM input for sub-01 is an annex symlink with no content."""
        nidm_in = Path(self.temp_dir) / "NIDM"
        target = nidm_in / "sub-01" / (f"ses-{session_label}" if session_label else "") / "nidm.ttl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to("../.git/annex/objects/missing")

        class Args:
            def __init__(self, test_instance):
                self.bids_dir = test_instance.bids_dir
                self.output_dir = test_instance.output_dir
                self.participant_label = "01"
                self.session_label = session_label
                self.modality = "T1w"
                self.max_voxel_size = 2.0
                self.method = "fusion"
                self.skip_nidm = False
                self.skip_ants = False
                self.ants_input = None
                self.num_threads = 1
                self.verbose = True
                self.skip_bids_validation = True
                self.nidm_input_dir = str(nidm_in)
                self.device = "cuda"
                self.fireants_batch_size = 5
                self.label_interpolation = "genericlabel"

        return Args(self)

    def test_unfetched_nidm_input_stops_both_levels_before_segmentation(self):
        """The lookup runs first, so an unfetched input fails in seconds
        rather than after a GPU segmentation; main() turns the raise into
        exit 1."""
        from src.run import NIDMInputNotRetrieved

        for level, session in ((process_participant, None), (process_session, "01")):
            with self.subTest(level=level.__name__):
                args = self._unfetched_nidm_args(session)
                with patch('src.run.ANTsSegmentation') as MockSegmenter, \
                     patch('src.run.nidm_conversion') as mock_nidm, \
                     patch('bids.BIDSLayout') as MockBIDSLayout:
                    mock_layout = MagicMock()
                    mock_layout.get_subjects.return_value = ['01']
                    mock_layout.get_sessions.return_value = ['01']
                    MockBIDSLayout.return_value = mock_layout

                    with self.assertRaises(NIDMInputNotRetrieved):
                        level(args, self.logger)

                    MockSegmenter.return_value.run_subject.assert_not_called()
                    mock_nidm.assert_not_called()

    # An input NIDM whose only subject agent has id `subject_id` (or none).
    @staticmethod
    def _input_nidm_text(subject_id):
        text = (
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "@prefix ndar: <https://ndar.nih.gov/api/datadictionary/v2/dataelement/> .\n"
            "@prefix nidm: <http://purl.org/nidash/nidm#> .\n"
            "<http://iri.nidash.org/project> a nidm:Project, prov:Activity .\n"
        )
        if subject_id is not None:
            text += (f"<http://iri.nidash.org/person> a prov:Agent, prov:Person ;"
                     f' ndar:src_subject_id "{subject_id}" .\n')
        return text

    def _run_with_input_nidm(self, level, session, subject_id, text=None):
        """Run a level for sub-01 with an input NIDM naming `subject_id` (or
        holding `text`); return (exit code, segmenter mock, nidm_conversion
        mock, error log). Every log message is kept in self.last_messages."""
        shutil.rmtree(Path(self.temp_dir) / "NIDM", ignore_errors=True)
        args = self._unfetched_nidm_args(session)
        nidm_in = Path(args.nidm_input_dir)
        shutil.rmtree(nidm_in)
        target = nidm_in / "sub-01" / (f"ses-{session}" if session else "") / "nidm.ttl"
        target.parent.mkdir(parents=True)
        target.write_text(text if text is not None else self._input_nidm_text(subject_id))
        with patch('src.run.ANTsSegmentation') as MockSegmenter, \
             patch('src.run.nidm_conversion', return_value=True) as mock_nidm, \
             patch('src.run.resolve_anat_choice') as mock_choice, \
             patch('src.run.save_processing_summary'), \
             patch('bids.BIDSLayout') as MockBIDSLayout, \
             self.assertLogs(self.logger, level="INFO") as logs:
            mock_layout = MagicMock()
            mock_layout.get_subjects.return_value = ['01']
            mock_layout.get_sessions.return_value = ['01']
            MockBIDSLayout.return_value = mock_layout
            MockSegmenter.return_value.run_subject.return_value = True
            mock_choice.return_value.chosen = None
            code = level(args, self.logger)
        self.last_messages = [r.getMessage() for r in logs.records]
        errors = [r.getMessage() for r in logs.records if r.levelno >= logging.ERROR]
        return code, MockSegmenter.return_value, mock_nidm, errors

    @staticmethod
    def _two_person_nidm_text(id_a, id_b):
        """Two person nodes matching sub-01; only person-b owns an anatomical
        MRI acquisition."""
        return (
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "@prefix ndar: <https://ndar.nih.gov/api/datadictionary/v2/dataelement/> .\n"
            "@prefix nidm: <http://purl.org/nidash/nidm#> .\n"
            "<http://iri.nidash.org/project> a nidm:Project, prov:Activity .\n"
            f'<http://iri.nidash.org/person-a> a prov:Agent, prov:Person ; ndar:src_subject_id "{id_a}" .\n'
            f'<http://iri.nidash.org/person-b> a prov:Agent, prov:Person ; ndar:src_subject_id "{id_b}" .\n'
            "<http://iri.nidash.org/acq> a nidm:AcquisitionObject ;\n"
            "    nidm:hadAcquisitionModality nidm:MagneticResonanceImaging ;\n"
            "    nidm:hadImageUsageType nidm:Anatomical ;\n"
            "    prov:wasGeneratedBy <http://iri.nidash.org/acq-activity> .\n"
            "<http://iri.nidash.org/acq-activity> a prov:Activity ;\n"
            "    prov:qualifiedAssociation [ a prov:Association ;"
            " prov:agent <http://iri.nidash.org/person-b> ] .\n"
        )

    def test_input_check_logs_the_node_it_chose_among_duplicates(self):
        """Two nodes store the subject's id and one owns the scan: the check
        passes and the log names the node the stats will go to."""
        for level, session in ((process_participant, None), (process_session, "01")):
            with self.subTest(level=level.__name__):
                code, segmenter, mock_nidm, errors = self._run_with_input_nidm(
                    level, session, None, text=self._two_person_nidm_text("01", "01"))
                self.assertEqual(code, 0, errors)
                segmenter.run_subject.assert_called_once()
                chosen = [m for m in self.last_messages if m.startswith("NIDM input check: ")]
                self.assertEqual(len(chosen), 1, self.last_messages)
                self.assertIn("Subject ID sub-01 matches 2 agents in the input NIDM", chosen[0])
                self.assertIn("using http://iri.nidash.org/person-b, the only one that owns "
                              "an anatomical MRI acquisition", chosen[0])

    def test_input_nidm_with_differing_stored_ids_fails_before_segmentation(self):
        """Two nodes match sub-01 only after normalisation ("01" and "sub-01");
        they may be different people, so the job fails even though exactly one
        owns the scan."""
        code, segmenter, mock_nidm, errors = self._run_with_input_nidm(
            process_participant, None, None, text=self._two_person_nidm_text("01", "sub-01"))
        self.assertEqual(code, 1)
        segmenter.run_subject.assert_not_called()
        mock_nidm.assert_not_called()
        self.assertTrue(any("their stored subject IDs differ (01, sub-01)" in e
                            for e in errors), errors)

    def test_input_nidm_without_the_subject_fails_before_segmentation(self):
        """The converter would refuse an input NIDM that holds other subjects
        but not this one; the app runs the converter's own lookup on it
        before segmenting, so the job fails in seconds, with its message."""
        for level, session in ((process_participant, None), (process_session, "01")):
            with self.subTest(level=level.__name__):
                code, segmenter, mock_nidm, errors = self._run_with_input_nidm(
                    level, session, "02")
                self.assertEqual(code, 1)
                segmenter.run_subject.assert_not_called()
                mock_nidm.assert_not_called()
                self.assertTrue(any(
                    "Subject ID sub-01 was not found in the input NIDM, which has "
                    "subject IDs: 02" in e for e in errors), errors)

    def test_input_nidm_with_the_subject_proceeds_to_segmentation(self):
        for level, session in ((process_participant, None), (process_session, "01")):
            for subject_id in ("1", "sub-01", None):  # None: no subjects, --forcenidm adds one
                with self.subTest(level=level.__name__, subject_id=subject_id):
                    code, segmenter, mock_nidm, errors = self._run_with_input_nidm(
                        level, session, subject_id)
                    self.assertEqual(code, 0, errors)
                    segmenter.run_subject.assert_called_once()
                    mock_nidm.assert_called_once()

    def test_process_participant_subject_not_found(self):
        """A participant label absent from the BIDS layout must fail fast,
        before touching the segmenter or the filesystem."""
        class Args:
            def __init__(self, test_instance):
                self.bids_dir = test_instance.bids_dir
                self.output_dir = test_instance.output_dir
                self.participant_label = "99"
                self.session_label = None
                self.modality = "T1w"
                self.max_voxel_size = 2.0
                self.method = "fusion"
                self.skip_nidm = False
                self.skip_ants = False
                self.ants_input = None
                self.num_threads = 1
                self.verbose = True
                self.skip_bids_validation = True
                self.nidm_input_dir = None
                self.device = "cuda"
                self.fireants_batch_size = 5
                self.label_interpolation = "genericlabel"

        args = Args(self)

        with patch('src.run.ANTsSegmentation') as MockSegmenter, \
             patch('src.run.nidm_conversion') as mock_nidm, \
             patch('bids.BIDSLayout') as MockBIDSLayout:
            mock_layout = MagicMock()
            mock_layout.get_subjects.return_value = ['01']  # 99 is not in here
            MockBIDSLayout.return_value = mock_layout
            mock_instance = MockSegmenter.return_value

            result = process_participant(args, self.logger)

            self.assertEqual(result, 1)
            mock_instance.run_subject.assert_not_called()
            mock_nidm.assert_not_called()

    def _resolve_without_sources(self, missing, present):
        """resolve_anat_choice under --skip-ants, with no recorded input."""
        from src.run import resolve_anat_choice

        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        anat = root / "bids" / "sub-01" / "anat"
        anat.mkdir(parents=True)
        for name in missing:
            (anat / name).symlink_to(anat / "no-such-object")
        for name in present:
            (anat / name).write_text("x")
        args = MagicMock(skip_ants=True, bids_dir=str(root / "bids"), modality="T1w",
                         max_voxel_size=None)
        segmenter = MagicMock(last_choice=None)
        return resolve_anat_choice(args, segmenter, root / "out", "01", None, MagicMock())

    def test_skip_ants_does_not_guess_past_a_missing_download(self):
        with self.assertRaises(FileNotFoundError) as caught:
            self._resolve_without_sources(["sub-01_run-1_T1w.nii.gz"],
                                          ["sub-01_run-2_T1w.nii.gz"])
        self.assertIn("datalad get sub-01/anat/sub-01_run-1_T1w.nii.gz`", str(caught.exception))
        self.assertNotIn("run-2", str(caught.exception))

    def test_skip_ants_keeps_a_single_image_that_is_not_downloaded(self):
        choice = self._resolve_without_sources(["sub-01_T1w.nii.gz"], [])
        self.assertEqual(choice.chosen.name, "sub-01_T1w.nii.gz")

    def test_process_participant_skip_ants_uses_existing_derivatives(self):
        """--skip-ants must not call run_subject, and with --ants-input set
        must redirect derivatives_dir there rather than the fresh output_dir
        (this is the BABS re-run-NIDM-only path)."""
        class Args:
            def __init__(self, test_instance, ants_input):
                self.bids_dir = test_instance.bids_dir
                self.output_dir = test_instance.output_dir
                self.participant_label = "01"
                self.session_label = None
                self.modality = "T1w"
                self.max_voxel_size = 2.0
                self.method = "fusion"
                self.skip_nidm = False
                self.skip_ants = True
                self.ants_input = ants_input
                self.num_threads = 1
                self.verbose = True
                self.skip_bids_validation = True
                self.nidm_input_dir = None
                self.device = "cuda"
                self.fireants_batch_size = 5
                self.label_interpolation = "genericlabel"

        existing_derivatives = os.path.join(self.temp_dir, "existing_derivatives")
        os.makedirs(existing_derivatives, exist_ok=True)
        args = Args(self, ants_input=existing_derivatives)

        with patch('src.run.ANTsSegmentation') as MockSegmenter, \
             patch('src.run.nidm_conversion') as mock_nidm, \
             patch('bids.BIDSLayout') as MockBIDSLayout:
            mock_layout = MagicMock()
            mock_layout.get_subjects.return_value = ['01']
            mock_layout.get.return_value = []
            MockBIDSLayout.return_value = mock_layout
            mock_instance = MockSegmenter.return_value
            mock_nidm.return_value = True

            result = process_participant(args, self.logger)

            mock_instance.run_subject.assert_not_called()
            self.assertEqual(result, 0)
            # nidm_conversion must have been pointed at ants_input, not the
            # fresh (empty) output_dir -- called with derivatives_dir as a
            # positional/keyword arg either way, so inspect the call.
            _, kwargs = mock_nidm.call_args
            self.assertEqual(str(kwargs.get("derivatives_dir")), existing_derivatives)

    def _skip_ants_args(self, ants_input):
        class Args:
            pass
        a = Args()
        a.bids_dir = self.bids_dir
        a.output_dir = self.output_dir
        a.participant_label = "01"
        a.session_label = None
        a.modality = "T1w"
        a.max_voxel_size = 2.0
        a.method = "fusion"
        a.skip_nidm = False
        a.skip_ants = True
        a.ants_input = ants_input
        a.num_threads = 1
        a.verbose = True
        a.skip_bids_validation = True
        a.nidm_input_dir = None
        a.device = "cuda"
        a.fireants_batch_size = 5
        a.label_interpolation = "genericlabel"
        return a

    def _run_skip_ants(self, table_effect, with_dseg=True, recorded_versions=None,
                       session=None):
        existing = Path(self.temp_dir) / "existing_for_table"
        subject_dir = existing / "sub-01" / (f"ses-{session}" if session else "")
        anat = subject_dir / "anat"
        anat.mkdir(parents=True, exist_ok=True)
        base = "sub-01" + (f"_ses-{session}" if session else "")
        if with_dseg:
            (anat / f"{base}_space-orig_dseg.nii.gz").write_text("x")
        if recorded_versions is not None:
            (subject_dir / "processing_summary.json").write_text(
                json.dumps({"version_info": recorded_versions, "success": 5}))
        args = self._skip_ants_args(str(existing))
        args.session_label = session
        with patch('src.run.ANTsSegmentation'), \
             patch('src.run.nidm_conversion', return_value=True) as mock_nidm, \
             patch('src.run.write_dseg_tsv', **table_effect) as mock_table, \
             patch('bids.BIDSLayout') as MockBIDSLayout:
            layout = MagicMock()
            layout.get_subjects.return_value = ['01']
            layout.get_sessions.return_value = [session] if session else []
            layout.get.return_value = []
            MockBIDSLayout.return_value = layout
            run = process_session if session else process_participant
            result = run(args, self.logger)
        self.skip_ants_summary_path = subject_dir / "processing_summary.json"
        return result, mock_table, mock_nidm, anat

    def test_skip_ants_writes_the_label_table_for_the_existing_dseg(self):
        result, mock_table, _, anat = self._run_skip_ants({})
        self.assertEqual(result, 0)
        mock_table.assert_called_once_with(anat / "sub-01_space-orig_dseg.nii.gz", "fusion")

    def test_skip_ants_fails_when_the_table_cannot_be_written(self):
        result, _, mock_nidm, _ = self._run_skip_ants({"side_effect": ValueError("17")})
        self.assertEqual(result, 1)
        mock_nidm.assert_not_called()

    def test_skip_ants_table_refusal_keeps_recorded_versions_and_names_the_cause(self):
        recorded = {"ants-nidm": {"version": "0.2.0"}, "ants": {"version": "0.5.0"}}
        result, _, mock_nidm, _ = self._run_skip_ants(
            {"side_effect": ValueError("ids 17 not accepted under the protocol")},
            recorded_versions=recorded)
        self.assertEqual(result, 1)
        mock_nidm.assert_not_called()
        summary = json.loads(self.skip_ants_summary_path.read_text())
        self.assertEqual(summary["version_info"], recorded)
        self.assertEqual(summary["failure"], 1)
        self.assertIn("ids 17 not accepted under the protocol", summary["failure_reason"])
        self.assertIn("label lookup table", summary["failure_reason"])

    def test_session_skip_ants_writes_the_label_table_for_the_existing_dseg(self):
        result, mock_table, _, anat = self._run_skip_ants({}, session="01")
        self.assertEqual(result, 0)
        mock_table.assert_called_once_with(
            anat / "sub-01_ses-01_space-orig_dseg.nii.gz", "fusion")

    def test_session_skip_ants_fails_when_the_table_cannot_be_written(self):
        recorded = {"ants-nidm": {"version": "0.2.0"}}
        result, _, mock_nidm, _ = self._run_skip_ants(
            {"side_effect": ValueError("17")}, recorded_versions=recorded, session="01")
        self.assertEqual(result, 1)
        mock_nidm.assert_not_called()
        summary = json.loads(self.skip_ants_summary_path.read_text())
        self.assertEqual(summary["version_info"], recorded)
        self.assertIn("17", summary["failure_reason"])

    def test_session_skip_ants_without_a_dseg_writes_no_table(self):
        result, mock_table, _, _ = self._run_skip_ants({}, with_dseg=False, session="01")
        mock_table.assert_not_called()

    def test_skip_ants_without_a_dseg_writes_no_table(self):
        result, mock_table, _, _ = self._run_skip_ants({}, with_dseg=False)
        mock_table.assert_not_called()

    def test_dataset_description_links_the_raw_dataset_for_bids_uris(self):
        test_dir = os.path.join(self.temp_dir, "test_links")
        os.makedirs(test_dir)
        create_dataset_description(test_dir, "1.0.0", bids_dir=self.bids_dir)
        with open(os.path.join(test_dir, "dataset_description.json")) as f:
            desc = json.load(f)
        expected = os.path.relpath(Path(self.bids_dir).resolve(), Path(test_dir).resolve())
        self.assertEqual(desc["DatasetLinks"], {"raw": Path(expected).as_posix()})
        self.assertFalse(desc["DatasetLinks"]["raw"].startswith(("/", "file:")))

    def test_dataset_description_link_for_a_bids_dir_beside_the_output(self):
        root = Path(self.temp_dir) / "study"
        (root / "bids").mkdir(parents=True)
        (root / "out").mkdir()
        create_dataset_description(root / "out", "1.0.0", bids_dir=root / "bids")
        desc = json.loads((root / "out" / "dataset_description.json").read_text())
        self.assertEqual(desc["DatasetLinks"], {"raw": "../bids"})

    def test_process_participant_skip_nidm_leaves_segmentation_result_alone(self):
        """--skip-nidm must not call nidm_conversion, and a successful
        segmentation with NIDM skipped is still reported as success -- the
        skip is a deliberate no-op, not a failure."""
        class Args:
            def __init__(self, test_instance):
                self.bids_dir = test_instance.bids_dir
                self.output_dir = test_instance.output_dir
                self.participant_label = "01"
                self.session_label = None
                self.modality = "T1w"
                self.max_voxel_size = 2.0
                self.method = "fusion"
                self.skip_nidm = True
                self.skip_ants = False
                self.ants_input = None
                self.num_threads = 1
                self.verbose = True
                self.skip_bids_validation = True
                self.nidm_input_dir = None
                self.device = "cuda"
                self.fireants_batch_size = 5
                self.label_interpolation = "genericlabel"

        args = Args(self)

        with patch('src.run.ANTsSegmentation') as MockSegmenter, \
             patch('src.run.nidm_conversion') as mock_nidm, \
             patch('bids.BIDSLayout') as MockBIDSLayout:
            mock_layout = MagicMock()
            mock_layout.get_subjects.return_value = ['01']
            MockBIDSLayout.return_value = mock_layout
            mock_instance = MockSegmenter.return_value
            mock_instance.run_subject.return_value = True

            result = process_participant(args, self.logger)

            self.assertEqual(result, 0)
            mock_instance.run_subject.assert_called_once()
            mock_nidm.assert_not_called()

    def test_process_session(self):
        """Test session level processing with NIDM conversion"""
        # Create session structure
        session_dir = os.path.join(self.bids_dir, "sub-01", "ses-01", "anat")
        os.makedirs(session_dir, exist_ok=True)
        with open(os.path.join(session_dir, "sub-01_ses-01_T1w.nii.gz"), "w") as f:
            f.write("dummy data")
        
        class Args:
            def __init__(self, test_instance):
                self.bids_dir = test_instance.bids_dir
                self.output_dir = test_instance.output_dir
                self.participant_label = "01"
                self.session_label = "01"
                self.modality = "T1w"
                self.max_voxel_size = 2.0
                self.method = "quick"
                self.skip_nidm = False
                self.skip_ants = False
                self.num_threads = 1
                self.verbose = True
                self.skip_bids_validation = True
                self.nidm_input_dir = None
                self.device = "cuda"
                self.fireants_batch_size = 0
                self.label_interpolation = "genericlabel"
        
        args = Args(self)
        
        # Create a real numpy array for testing
        test_array = np.zeros((10, 10, 10))
        test_array[5:8, 5:8, 5:8] = 1  # Create some non-zero values
        
        # Create mock segmentation results
        mock_seg = MagicMock()
        mock_seg.numpy.return_value = test_array
        mock_seg.spacing = [1.0, 1.0, 1.0]
        
        mock_prob = MagicMock()
        mock_prob.numpy.return_value = test_array
        mock_prob.spacing = [1.0, 1.0, 1.0]
        
        segmentation_results = {
            'segmentation': mock_seg,
            'probabilityimages': [mock_prob, mock_prob, mock_prob],
            'BrainSegmentationN4': mock_seg,
            'BrainExtractionMask': mock_seg
        }
        
        with patch('src.run.ANTsSegmentation') as MockSegmenter, \
             patch('src.run.nidm_conversion') as mock_nidm, \
             patch('bids.BIDSLayout') as MockBIDSLayout:
            
            # Configure BIDSLayout mock
            mock_layout = MagicMock()
            mock_layout.get_subjects.return_value = ['01']
            mock_layout.get_sessions.return_value = ['01']
            MockBIDSLayout.return_value = mock_layout
            
            # Create and configure the mock segmenter instance
            mock_instance = MockSegmenter.return_value
            
            # Configure the run_subject method
            def mock_run_subject(subject_id, session_label=None, method='fusion', choice=None):
                # Create BIDS-compliant output directories with sub-*/[ses-*]/ structure
                # subject_id comes in as "sub-01", session_label as "ses-01"
                bids_subject = subject_id.replace('sub-', '') if subject_id.startswith('sub-') else subject_id
                seg_base = f"sub-{bids_subject}"
                subject_dir = os.path.join(self.output_dir, f'sub-{bids_subject}')
                if session_label:
                    bids_session = session_label.replace('ses-', '') if session_label.startswith('ses-') else session_label
                    subject_dir = os.path.join(subject_dir, f'ses-{bids_session}')
                    seg_base += f"_ses-{bids_session}"

                anat_dir = os.path.join(subject_dir, 'anat')
                stats_dir = os.path.join(subject_dir, 'stats')
                os.makedirs(anat_dir, exist_ok=True)
                os.makedirs(stats_dir, exist_ok=True)

                # Create dummy stats files with subject prefix
                with open(os.path.join(stats_dir, f'{seg_base}_antslabelstats.csv'), 'w') as f:
                    f.write("Label,Volume\n1,1000.0\n2,2000.0\n")
                with open(os.path.join(stats_dir, f'{seg_base}_antsbrainvols.csv'), 'w') as f:
                    f.write("Name,Value\nBVOL,3000.0\n")

                # Create dummy segmentation file
                with open(os.path.join(anat_dir, f"{seg_base}_space-orig_dseg.nii.gz"), 'w') as f:
                    f.write("dummy segmentation")

                return True

            mock_instance.run_subject.side_effect = mock_run_subject
            mock_instance.segment_image.return_value = segmentation_results

            # Configure NIDM mock
            mock_nidm.return_value = True

            # Run processing
            result = process_session(args, self.logger)

            # Verify results
            self.assertEqual(result, 0)
            mock_instance.run_subject.assert_called_once_with(
                "sub-01", "ses-01", method="quick", choice=ANY)
            mock_nidm.assert_called_once()

    def test_bids_version_is_a_spec_version(self):
        """BIDSVersion must be a BIDS *spec* version, not a library version.

        pybids' package version is 0.x; if BIDS_VERSION ever gets sourced from a
        library again this catches it.
        """
        major, minor = BIDS_VERSION.split(".")[:2]
        self.assertGreaterEqual(int(major), 1,
                                f"BIDS_VERSION {BIDS_VERSION!r} looks like a package version")
        self.assertTrue(minor.isdigit())

    def test_create_dataset_description(self):
        """Test creation of dataset_description.json"""
        test_dir = os.path.join(self.temp_dir, "test_desc")
        os.makedirs(test_dir)

        create_dataset_description(test_dir, "1.0.0")

        # Check if file exists
        desc_file = os.path.join(test_dir, "dataset_description.json")
        self.assertTrue(os.path.exists(desc_file))

        # Check content
        with open(desc_file) as f:
            desc = json.load(f)
            self.assertEqual(desc["BIDSVersion"], BIDS_VERSION)
            self.assertEqual(desc["GeneratedBy"][0]["Version"], "1.0.0")

    def test_processing_summary_lands_inside_subject_dir(self):
        """BABS zips only sub-<id>/, so the summary must be written inside it."""
        subject_dir = subject_output_dir(self.output_dir, "01")
        path = save_processing_summary(
            logger=self.logger,
            subject_dir=subject_dir,
            bids_subject="01",
            bids_session=None,
            app_version=APP_VERSION,
            succeeded=True,
            nidm_written=True,
        )
        self.assertEqual(path, subject_dir / "processing_summary.json")
        with open(path) as f:
            summary = json.load(f)
        self.assertEqual(summary["success"], 1)
        self.assertEqual(summary["failure"], 0)
        self.assertEqual(summary["success_list"], ["sub-01"])
        self.assertEqual(summary["version_info"]["ants-nidm"]["version"], APP_VERSION)
        self.assertIn("ants", summary["version_info"])

    def test_processing_summary_records_failure(self):
        """A failed subject is recorded as such, with the session in its label."""
        subject_dir = subject_output_dir(self.output_dir, "01", "baseline")
        path = save_processing_summary(
            logger=self.logger,
            subject_dir=subject_dir,
            bids_subject="01",
            bids_session="baseline",
            app_version=APP_VERSION,
            succeeded=False,
            nidm_written=False,
        )
        with open(path) as f:
            summary = json.load(f)
        self.assertEqual(summary["failure_list"], ["sub-01_ses-baseline"])
        self.assertFalse(summary["nidm_written"])

    def test_processing_summary_records_the_input_used(self):
        """The segmented image and any skipped alternatives are recorded,
        relative to the BIDS root."""
        bids = Path(self.temp_dir) / "bids_inputs"
        anat = bids / "sub-01" / "ses-1" / "anat"
        anat.mkdir(parents=True)
        used = anat / "sub-01_ses-1_run-1_T1w.nii.gz"
        other = anat / "sub-01_ses-1_acq-hires_run-1_T1w.nii.gz"
        path = save_processing_summary(
            logger=self.logger,
            subject_dir=subject_output_dir(self.output_dir, "01", "1"),
            bids_subject="01", bids_session="1", app_version=APP_VERSION,
            succeeded=True, nidm_written=True,
            bids_dir=bids, failure_reason=None,
            anat_choice=AnatChoice(used, [other], [(anat / "sub-01_ses-1_acq-lo_T1w.nii.gz", (1.5, 1.5, 4.0))]),
        )
        with open(path) as f:
            summary = json.load(f)
        self.assertEqual(summary["input_file"], "sub-01/ses-1/anat/sub-01_ses-1_run-1_T1w.nii.gz")
        self.assertEqual(summary["inputs_not_used"],
                         ["sub-01/ses-1/anat/sub-01_ses-1_acq-hires_run-1_T1w.nii.gz"])
        self.assertEqual(summary["inputs_too_coarse"],
                         {"sub-01/ses-1/anat/sub-01_ses-1_acq-lo_T1w.nii.gz": [1.5, 1.5, 4.0]})

    def test_processing_summary_records_failure_reason(self):
        path = save_processing_summary(
            logger=self.logger, subject_dir=subject_output_dir(self.output_dir, "01"),
            bids_subject="01", bids_session=None, app_version=APP_VERSION,
            succeeded=False, nidm_written=False,
            failure_reason="every T1w image is coarser than 2.0 mm",
        )
        with open(path) as f:
            self.assertEqual(json.load(f)["failure_reason"], "every T1w image is coarser than 2.0 mm")

    def test_subject_output_dir(self):
        """Per-subject output dir is the zip unit: no app wrapper, no nidm/."""
        self.assertEqual(str(subject_output_dir("/out", "01")), "/out/sub-01")
        self.assertEqual(str(subject_output_dir("/out", "01", "baseline")),
                         "/out/sub-01/ses-baseline")

    def test_no_cross_subject_nidm_collision(self):
        """Two subjects must never resolve to the same NIDM output path."""
        a = subject_output_dir(self.output_dir, "01") / "nidm.ttl"
        b = subject_output_dir(self.output_dir, "02") / "nidm.ttl"
        self.assertNotEqual(a, b)

    def test_find_nidm_input_file_per_subject_nidm_ttl(self):
        """sub-<id>/nidm.ttl is the layout the shared NIDM datasets use."""
        nidm_in = Path(self.temp_dir) / "NIDM"
        (nidm_in / "sub-01").mkdir(parents=True)
        target = nidm_in / "sub-01" / "nidm.ttl"
        target.write_text("")
        (nidm_in / "nidm.ttl").write_text("")  # dataset-level fallback

        # Per-subject file wins over the dataset-level fallback
        self.assertEqual(find_nidm_input_file(nidm_in, "01"), target)
        # Unknown subject falls back to the dataset-level file
        self.assertEqual(find_nidm_input_file(nidm_in, "99"), nidm_in / "nidm.ttl")
        # Session-nested form
        sess = nidm_in / "sub-02" / "ses-baseline"
        sess.mkdir(parents=True)
        (sess / "nidm.ttl").write_text("")
        self.assertEqual(find_nidm_input_file(nidm_in, "02", "baseline"),
                         sess / "nidm.ttl")

    def test_unfetched_annex_nidm_input_is_an_error_not_a_miss(self):
        """A dangling symlink is what datalad leaves before `datalad get`.
        Falling through to the dataset-level file, or to no input at all,
        would build nidm.ttl without the subject's demographics and exit 0."""
        from src.run import NIDMInputNotRetrieved

        nidm_in = Path(self.temp_dir) / "NIDM"
        (nidm_in / "sub-01").mkdir(parents=True)
        (nidm_in / "sub-01" / "nidm.ttl").symlink_to(
            "../.git/annex/objects/missing")
        (nidm_in / "nidm.ttl").write_text("")

        with self.assertRaises(NIDMInputNotRetrieved):
            find_nidm_input_file(nidm_in, "01")

        # Only the first candidate present decides: a fetched per-subject
        # file still wins over a dangling lower-priority one.
        (nidm_in / "sub-02").mkdir()
        (nidm_in / "sub-02" / "nidm.ttl").write_text("")
        (nidm_in / "sub-02.ttl").symlink_to("missing")
        self.assertEqual(find_nidm_input_file(nidm_in, "02"),
                         nidm_in / "sub-02" / "nidm.ttl")

    def test_nidm_input_miss_is_logged_as_a_warning(self):
        import logging

        nidm_in = Path(self.temp_dir) / "NIDM"
        nidm_in.mkdir()
        logger = logging.getLogger("ants-nidm-test")

        with self.assertLogs(logger, level="WARNING") as logs:
            self.assertIsNone(
                find_nidm_input_file(nidm_in, "01", "baseline", logger=logger))
        self.assertIn("sub-01 ses-baseline", logs.output[0])

        # No input directory at all is not a miss worth warning about.
        from unittest.mock import MagicMock
        quiet = MagicMock()
        self.assertIsNone(find_nidm_input_file(None, "01", logger=quiet))
        quiet.warning.assert_not_called()

    def test_device_defaults_to_cuda(self):
        import sys
        from unittest.mock import patch

        from src.run import parse_arguments

        argv = ["ants-nidm", "/bids", "/out", "participant"]
        with patch.object(sys, "argv", argv):
            args = parse_arguments()
        self.assertEqual(args.device, "cuda")
        self.assertEqual(args.fireants_batch_size, 5)
        self.assertEqual(args.label_interpolation, "genericlabel")

    def test_device_and_engine_options_are_parsed(self):
        import sys
        from unittest.mock import patch

        from src.run import parse_arguments

        argv = [
            "ants-nidm", "/bids", "/out", "participant",
            "--device", "cpu",
            "--fireants-batch-size", "5",
            "--label-interpolation", "nearest",
        ]
        with patch.object(sys, "argv", argv):
            args = parse_arguments()
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.fireants_batch_size, 5)
        self.assertEqual(args.label_interpolation, "nearest")

    def test_skip_ants_requires_the_method_that_made_the_input(self):
        """--skip-ants names the structures of --ants-input with the protocol
        of --method. Defaulting to fusion would name quick derivatives (aseg
        ids) with the Neuromorphometrics table: a valid, wrong NIDM file."""
        import sys
        from unittest.mock import patch

        from src.run import parse_arguments

        base = ["ants-nidm", "/bids", "/out", "participant", "--skip-ants", "--ants-input", "/in"]
        with patch.object(sys, "argv", base), self.assertRaises(SystemExit):
            parse_arguments()
        with patch.object(sys, "argv", base + ["--method", "quick"]):
            self.assertEqual(parse_arguments().method, "quick")
        with patch.object(sys, "argv", ["ants-nidm", "/bids", "/out", "participant"]):
            self.assertEqual(parse_arguments().method, "fusion")

    def test_invalid_device_is_rejected(self):
        import sys
        from unittest.mock import patch

        from src.run import parse_arguments

        argv = ["ants-nidm", "/bids", "/out", "participant", "--device", "mps"]
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
            parse_arguments()

    def test_negative_batch_size_is_rejected(self):
        import sys
        from unittest.mock import patch

        from src.run import parse_arguments

        argv = ["ants-nidm", "/bids", "/out", "participant",
                "--fireants-batch-size", "-2"]
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
            parse_arguments()

    def test_empty_bids_dir_or_output_dir_is_rejected(self):
        """An empty BIDS_DIR or OUTPUT_DIR is an unset variable in a wrapper
        script. Path("") is the current directory, so the app used to read
        the job's start directory as the dataset, or create logs/ there and
        then crash on makedirs(""). Both are usage errors, raised before
        anything is written."""
        import contextlib
        import io
        import os
        import sys
        from unittest.mock import patch

        from src.run import main, parse_arguments

        def run_main(bids_dir, output_dir):
            """Run main() from an empty directory; return (exit code, stderr,
            what it left there)."""
            start = tempfile.mkdtemp(dir=self.temp_dir)
            err = io.StringIO()
            argv = ["ants-nidm", bids_dir, output_dir, "participant",
                    "--participant-label", "01"]
            previous = os.getcwd()
            os.chdir(start)
            try:
                with patch.object(sys, "argv", argv), \
                     contextlib.redirect_stderr(err), \
                     self.assertRaises(SystemExit) as caught:
                    main()
            finally:
                os.chdir(previous)
            return caught.exception.code, err.getvalue(), os.listdir(start)

        # The other argument names a path inside the temp dir, so a build
        # without the check writes there and nowhere else.
        other_out = os.path.join(self.temp_dir, "given_out")
        other_bids = os.path.join(self.temp_dir, "given_bids")
        for empty in ("", "   "):
            with self.subTest(bids_dir=empty):
                code, message, left = run_main(empty, other_out)
                self.assertEqual(code, 2)
                # The usage line lists every argument, so check the sentence.
                self.assertIn("bids_dir must not be empty", message)
                self.assertEqual(left, [])
                self.assertFalse(os.path.exists(other_out))
            with self.subTest(output_dir=empty):
                code, message, left = run_main(other_bids, empty)
                self.assertEqual(code, 2)
                self.assertIn("output_dir must not be empty", message)
                self.assertEqual(left, [])

        # A relative path, the current directory included, is still accepted.
        with patch.object(sys, "argv", ["ants-nidm", ".", "out", "participant"]):
            args = parse_arguments()
        self.assertEqual((args.bids_dir, args.output_dir), (".", "out"))

    def test_missing_explicit_nidm_input_dir_is_rejected(self):
        """An explicit --nidm-input-dir that is not a directory is a typo or a
        missing mount; it used to warn and build NIDM without the input. So is
        an empty directory. The default stays unchecked because BABS relies
        on it being optional."""
        import sys
        from unittest.mock import patch

        from src.run import parse_arguments

        import contextlib
        import io

        base = ["ants-nidm", "/bids", "/out", "participant"]

        def rejection(value):
            err = io.StringIO()
            with patch.object(sys, "argv", base + ["--nidm-input-dir", value]), \
                 contextlib.redirect_stderr(err), \
                 self.assertRaises(SystemExit):
                parse_arguments()
            return err.getvalue()

        missing = Path(self.temp_dir) / "no_such_nidm"
        # Executable, so only the directory check can reject it.
        a_file = Path(self.temp_dir) / "nidm.ttl"
        a_file.write_text("")
        a_file.chmod(0o755)
        # A symlink loop (ELOOP) and a path through a file (ENOTDIR) are
        # not directories either, not inaccessible ones.
        loop = Path(self.temp_dir) / "loop_nidm"
        loop.symlink_to(loop)
        through_file = a_file / "nidm"
        for bad in (str(missing), str(a_file), str(loop), str(through_file)):
            with self.subTest(path=bad):
                self.assertIn("is not a directory", rejection(bad))
        # "" is what an unset variable in a wrapper passes; it must not
        # silently mean the current directory, and the message names the
        # cause rather than sending the user to check mounts.
        for blank in ("", "   "):
            with self.subTest(path=blank):
                message = rejection(blank)
                self.assertIn("--nidm-input-dir must not be empty", message)
                self.assertNotIn("mounted", message)

        if os.geteuid() != 0:
            # Without search permission: a usage error now, not a
            # PermissionError mid-run.
            locked = Path(self.temp_dir) / "locked_nidm"
            locked.mkdir(mode=0)
            # Under a parent without search permission, is_dir() itself
            # raises; that is a usage error too, not a traceback.
            hidden = locked / "nidm"
            try:
                self.assertIn("is not searchable", rejection(str(locked)))
                self.assertIn("cannot be accessed", rejection(str(hidden)))
                # Python 3.14's Path.is_dir() returns False on EACCES
                # instead of raising; the check must not depend on it.
                with patch.object(Path, "is_dir", return_value=False):
                    self.assertIn("cannot be accessed", rejection(str(hidden)))
            finally:
                locked.chmod(0o700)

            # The lookup never lists the directory, so search permission
            # alone is enough.
            search_only = Path(self.temp_dir) / "search_only_nidm"
            search_only.mkdir()
            search_only.chmod(0o100)
            try:
                with patch.object(sys, "argv", base + ["--nidm-input-dir", str(search_only)]):
                    self.assertEqual(parse_arguments().nidm_input_dir, str(search_only))
            finally:
                search_only.chmod(0o700)

        # No entries at all: an uninstalled datalad subdataset or an empty
        # mount, which would build every subject's NIDM without its input.
        empty = Path(self.temp_dir) / "empty_nidm"
        empty.mkdir()
        message = rejection(str(empty))
        self.assertIn("is empty", message)
        # Installing alone leaves annex symlinks without content, which the
        # lookup then rejects, so the message names both steps.
        self.assertIn("'datalad get -n' installs it", message)
        self.assertIn("'datalad get' fetches the NIDM files", message)
        # Any entry counts, even one the lookup would not use for this subject.
        (empty / "sub-02").mkdir()
        with patch.object(sys, "argv", base + ["--nidm-input-dir", str(empty)]):
            self.assertEqual(parse_arguments().nidm_input_dir, str(empty))
        with patch.object(sys, "argv", base):
            self.assertIsNone(parse_arguments().nidm_input_dir)

    def test_prob_threshold_is_rejected(self):
        """--prob-threshold was accepted but never read by either method, so a
        value passed to it changed nothing. It is now an unknown argument."""
        import sys
        from unittest.mock import patch

        from src.run import parse_arguments

        argv = ["ants-nidm", "/bids", "/out", "participant", "--prob-threshold", "0.3"]
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
            parse_arguments()

    def test_anat_choice_reuses_the_segmenters_choice(self):
        """The recorded input is the one segmented, not a second choice."""
        from types import SimpleNamespace

        from src.run import resolve_anat_choice

        made = AnatChoice(Path("/bids/sub-01/anat/sub-01_T1w.nii.gz"), [], [])
        segmenter = SimpleNamespace(last_choice=made)
        args = SimpleNamespace(skip_ants=False, bids_dir="/bids", modality="T1w",
                               max_voxel_size=2.0)
        with patch("src.run.choose_anat_input", side_effect=AssertionError("chose again")):
            got = resolve_anat_choice(args, segmenter, "/out", "01", None,
                                      logging.getLogger("t"))
        self.assertIs(got, made)

    def test_skip_ants_records_the_input_from_the_sidecar(self):
        from types import SimpleNamespace

        from src.run import resolve_anat_choice

        out = Path(self.temp_dir) / "derivs"
        anat = out / "sub-01" / "ses-1" / "anat"
        anat.mkdir(parents=True)
        (anat / "sub-01_ses-1_space-orig_dseg.json").write_text(json.dumps(
            {"Sources": ["bids:raw:sub-01/ses-1/anat/sub-01_ses-1_run-2_T1w.nii.gz"]}))
        args = SimpleNamespace(skip_ants=True, bids_dir="/bids", modality="T1w",
                               max_voxel_size=2.0)
        with patch("src.run.choose_anat_input", side_effect=AssertionError("chose again")):
            got = resolve_anat_choice(args, None, out, "01", "1", logging.getLogger("t"))
        self.assertEqual(got.chosen, Path("/bids/sub-01/ses-1/anat/sub-01_ses-1_run-2_T1w.nii.gz"))

    def test_skip_ants_without_a_recorded_input_chooses_again_and_warns(self):
        from types import SimpleNamespace

        from src.run import resolve_anat_choice

        fresh = AnatChoice(None, [], [])
        args = SimpleNamespace(skip_ants=True, bids_dir="/bids", modality="T1w",
                               max_voxel_size=2.0)
        with patch("src.run.choose_anat_input", return_value=fresh) as choose, \
                self.assertLogs("t", level="WARNING"):
            got = resolve_anat_choice(args, None, Path(self.temp_dir), "01", None,
                                      logging.getLogger("t"))
        self.assertIs(got, fresh)
        choose.assert_called_once()

class TestJobInputChoices(unittest.TestCase):
    """Jobs follow the choices table and keep the warnings."""

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.temp_dir)
        self.bids = self.temp_dir / "bids"
        self.out = self.temp_dir / "out"
        self.bids.mkdir()
        self.table = self.temp_dir / "input_choices.tsv"

    def _image(self, name="", session=None):
        import nibabel as nib
        folder = self.bids / "sub-01"
        prefix = "sub-01"
        if session:
            folder /= f"ses-{session}"
            prefix += f"_ses-{session}"
        name = f"_{name}" if name else ""
        path = folder / "anat" / f"{prefix}{name}_T1w.nii.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(np.zeros((50, 50, 50), dtype=np.uint8),
                                 np.diag([2.0, 2.0, 2.0, 1.0])), str(path))
        return path

    def _write_table(self, uses, reviewed="yes", session=None):
        """One row per run, `uses` being the use cell of run 1, 2, ..."""
        folder = "sub-01/" + (f"ses-{session}/" if session else "")
        prefix = "sub-01" + (f"_ses-{session}" if session else "")
        lines = ["participant_id\tsession_id\tfilename\tvoxel_size_mm\tflag\t"
                 "default\tuse\treviewed"]
        for run, use in enumerate(uses, 1):
            lines.append("\t".join([
                "sub-01", f"ses-{session}" if session else "n/a",
                f"{folder}anat/{prefix}_run-{run}_T1w.nii.gz", "2 x 2 x 2",
                "several_runs", "yes" if run == 1 else "no", use, reviewed]))
        self.table.write_text("\n".join(lines) + "\n")

    def _job(self, *options, session=None, label="01", skip_nidm=True,
             segmented=True, converted=True):
        """main() with a fake segmenter and converter: (status, segmenter, nidm)."""
        argv = ["ants-nidm", str(self.bids), str(self.out), "participant",
                "--participant-label", label, *map(str, options)]
        if session:
            argv += ["--session-label", session]
        if skip_nidm:
            argv.append("--skip-nidm")
        layout = MagicMock()
        layout.get_subjects.return_value = ["01"]
        layout.get_sessions.return_value = ["1"]
        with patch("src.run.ANTsSegmentation") as MockSegmenter, \
             patch("src.run.nidm_conversion", return_value=converted) as mock_nidm, \
             patch("src.run.BIDSLayout", return_value=layout), \
             patch("src.run.setup_logger", return_value=logging.getLogger("job")), \
             patch.object(sys, "argv", argv):
            segmenter = MockSegmenter.return_value
            segmenter.last_failure_reason = None

            def run_subject(subject_id, session_label=None, method="fusion",
                            choice=None):
                segmenter.last_choice = choice
                return segmented

            segmenter.run_subject.side_effect = run_subject
            status = main()
        return status, segmenter, mock_nidm

    def _folder(self, session=None):
        folder = self.out / "sub-01"
        return folder / f"ses-{session}" if session else folder

    def _summary(self, session=None):
        return json.loads(
            (self._folder(session) / "processing_summary.json").read_text())

    def _files(self):
        return {p.relative_to(self.out).as_posix(): p.read_bytes()
                for p in self.out.rglob("*") if p.is_file()}

    def test_the_table_image_reaches_segmenter_summary_and_nidm(self):
        self._image("run-1", "1")
        second = self._image("run-2", "1")
        self._write_table(["no", "yes"], session="1")
        for label, session in (("01", "1"), ("sub-01", "ses-1")):
            with self.subTest(label=label):
                status, segmenter, mock_nidm = self._job(
                    "--input-choices", self.table, label=label, session=session,
                    skip_nidm=False)

                self.assertEqual(status, 0)
                choice = segmenter.run_subject.call_args.kwargs["choice"]
                self.assertEqual(choice.chosen, second)
                self.assertEqual(mock_nidm.call_args.kwargs["input_file"], second)
                summary = self._summary("1")
                self.assertEqual(summary["input_file"],
                                 "sub-01/ses-1/anat/sub-01_ses-1_run-2_T1w.nii.gz")
                self.assertEqual(summary["input_choice"], {
                    "decided_by": "user", "flags": ["several_runs"],
                    "warnings": []})
                self.assertFalse((self._folder("1") / "input_warnings.txt").exists())

    def test_a_flagged_session_keeps_its_warning(self):
        self._image("run-1", "1")
        self._image("run-2", "1")

        status, _, _ = self._job(session="1")

        self.assertEqual(status, 0)
        text = (self._folder("1") / "input_warnings.txt").read_text()
        self.assertIn("WARNING sub-01 ses-1: 2 T1w images differ only", text)
        self.assertNotIn(str(self.temp_dir), text)
        summary = self._summary("1")
        self.assertEqual(summary["input_choice"]["decided_by"], "default")
        self.assertEqual(len(summary["input_choice"]["warnings"]), 1)

    def test_a_clean_run_removes_an_old_warning_file(self):
        self._image()
        self._folder().mkdir(parents=True)
        (self._folder() / "input_warnings.txt").write_text("old")

        status, _, _ = self._job()

        self.assertEqual(status, 0)
        self.assertFalse((self._folder() / "input_warnings.txt").exists())

    def test_an_unflagged_summary_gains_only_input_choice(self):
        self._image()

        self._job()

        summary = self._summary()
        self.assertEqual(summary.pop("input_choice"),
                         {"decided_by": "default", "flags": [], "warnings": []})
        self.assertEqual(sorted(summary), [
            "failure", "failure_list", "input_file", "inputs_not_used",
            "inputs_too_coarse", "nidm_written", "skipped", "skipped_list",
            "success", "success_list", "total", "version_info"])

    def test_a_left_out_session_is_skipped(self):
        self._image("run-1")
        self._image("run-2")
        self._write_table(["no", "no"])
        self._folder().mkdir(parents=True)
        (self._folder() / "input_warnings.txt").write_text("old")

        # No NIDM input is looked for, so a broken one does not matter.
        with patch("src.run.find_nidm_input_file",
                   side_effect=AssertionError("looked for NIDM")):
            status, segmenter, mock_nidm = self._job(
                "--input-choices", self.table, skip_nidm=False)

        self.assertEqual(status, 0)
        segmenter.run_subject.assert_not_called()
        mock_nidm.assert_not_called()
        summary = self._summary()
        self.assertEqual(
            (summary["skipped"], summary["success"], summary["failure"],
             summary["skipped_list"], summary["nidm_written"]),
            (1, 0, 0, ["sub-01"], False))
        self.assertEqual(summary["input_choice"]["decided_by"], "user")
        self.assertFalse((self._folder() / "input_warnings.txt").exists())

    def test_a_left_out_session_with_earlier_outputs_fails_and_changes_nothing(self):
        self._image("run-1")
        self._image("run-2")
        self._write_table(["no", "no"])
        self._folder().mkdir(parents=True)
        for name in ("nidm.ttl", "processing_summary.json", "input_warnings.txt"):
            (self._folder() / name).write_text("old")
        before = self._files()

        with self.assertLogs("job", level="ERROR") as logs:
            status, segmenter, _ = self._job("--input-choices", self.table)

        self.assertEqual(status, 1)
        segmenter.run_subject.assert_not_called()
        after = self._files()
        after.pop("dataset_description.json")
        self.assertEqual(after, before)
        self.assertIn("sub-01/nidm.ttl", "\n".join(logs.output))

    def test_an_unfinished_table_fails_before_segmentation(self):
        self._image("run-1")
        self._image("run-2")
        self._write_table(["no", "no"], reviewed="no")

        status, segmenter, _ = self._job("--input-choices", self.table)

        self.assertEqual(status, 1)
        segmenter.run_subject.assert_not_called()
        summary = self._summary()
        self.assertEqual((summary["failure"], summary["success"]), (1, 0))
        self.assertIn("no image is marked", summary["failure_reason"])
        self.assertNotIn("input_file", summary)

    def test_warning_file_only_when_the_segmentation_succeeded(self):
        self._image("run-1", "1")
        self._image("run-2", "1")
        for outcome, written in (({"segmented": False}, False),
                                 ({"converted": False, "skip_nidm": False}, True)):
            with self.subTest(outcome=outcome):
                status, _, _ = self._job(session="1", **outcome)

                self.assertEqual(status, 1)
                self.assertEqual(
                    (self._folder("1") / "input_warnings.txt").exists(), written)
                self.assertEqual(
                    len(self._summary("1")["input_choice"]["warnings"]), 1)

    def test_left_out_session_of_a_session_level_job(self):
        self._image("run-1", "1")
        self._image("run-2", "1")
        self._write_table(["no", "no"], session="1")
        self._image("run-3", "1")  # not in the table
        self._folder("1").mkdir(parents=True)
        (self._folder("1") / "input_warnings.txt").write_text("old")

        with self.assertLogs("job", level="WARNING") as logs:
            status, segmenter, _ = self._job(
                "--input-choices", self.table, session="1")

        self.assertEqual(status, 0)
        segmenter.run_subject.assert_not_called()
        self.assertFalse((self._folder("1") / "input_warnings.txt").exists())
        summary = self._summary("1")
        self.assertEqual(summary["skipped_list"], ["sub-01_ses-1"])
        (warning,) = summary["input_choice"]["warnings"]
        self.assertIn("sub-01_ses-1_run-3_T1w.nii.gz", warning)
        self.assertIn(warning, "\n".join(logs.output))

    def test_a_clean_session_run_removes_an_old_warning_file(self):
        self._image(session="1")
        self._folder("1").mkdir(parents=True)
        (self._folder("1") / "input_warnings.txt").write_text("old")

        status, _, _ = self._job(session="1")

        self.assertEqual(status, 0)
        self.assertFalse((self._folder("1") / "input_warnings.txt").exists())

    def _earlier_run(self, folder, segmented, summary):
        """Outputs of a run that segmented `segmented`, as far as --skip-ants
        reads them, with `summary` as its processing_summary.json."""
        (folder / "anat").mkdir(parents=True, exist_ok=True)
        if segmented:
            source = segmented.relative_to(self.bids).as_posix()
            sidecar = segmented.name.replace("_T1w.nii.gz", "_space-orig_dseg.json")
            (folder / "anat" / sidecar).write_text(
                json.dumps({"Sources": [f"bids:raw:{source}"]}))
        (folder / "processing_summary.json").write_text(json.dumps(summary))

    def test_skip_ants_copies_input_choice_only_for_the_segmented_image(self):
        first, second = self._image("run-1"), self._image("run-2")
        existing = self.temp_dir / "existing"
        folder = existing / "sub-01"
        recorded = {"decided_by": "user", "flags": [], "warnings": []}
        named = {"input_choice": recorded,
                 "input_file": "sub-01/anat/sub-01_run-1_T1w.nii.gz"}
        other = dict(named, input_file="sub-01/anat/sub-01_run-2_T1w.nii.gz")
        for case, segmented, summary, copied in (
                ("same image", first, named, True),
                ("only NIDM failed", first, dict(named, failure=1), True),
                ("a later job chose another image", first, other, False),
                ("a later job failed to segment", first,
                 dict(named, failure_reason="out of memory"), False),
                ("a later job left it out", first, dict(named, skipped=1), False),
                ("no record of the segmented image", None, named, False),
                ("no input file in the summary", first,
                 {"input_choice": recorded}, False)):
            with self.subTest(case):
                shutil.rmtree(existing, ignore_errors=True)
                self._earlier_run(folder, segmented, summary)

                with self.assertLogs("job", level="INFO") as logs:
                    status, _, _ = self._job(
                        "--skip-ants", "--ants-input", existing, "--method", "quick")

                self.assertEqual(status, 0)
                written = json.loads((folder / "processing_summary.json").read_text())
                self.assertEqual(written.get("input_choice"),
                                 recorded if copied else None)
                self.assertEqual("input_choice was not copied" in "\n".join(logs.output),
                                 not copied)

    def test_skip_ants_after_a_failed_job_that_chose_another_image(self):
        first = self._image("run-1")
        self._image("run-2")
        self.assertEqual(self._job()[0], 0)
        self._earlier_run(self._folder(), first, self._summary())
        self._write_table(["no", "yes"])
        self.assertEqual(
            self._job("--input-choices", self.table, segmented=False)[0], 1)

        status, _, _ = self._job(
            "--skip-ants", "--ants-input", self.out, "--method", "quick")

        self.assertEqual(status, 0)
        summary = self._summary()
        self.assertEqual(summary["input_file"],
                         "sub-01/anat/sub-01_run-1_T1w.nii.gz")
        self.assertNotIn("input_choice", summary)

    def test_session_skip_ants_keeps_the_recorded_input_choice(self):
        image = self._image(session="1")
        existing = self.temp_dir / "existing"
        folder = existing / "sub-01" / "ses-1"
        recorded = {"decided_by": "user", "flags": [], "warnings": ["a warning"]}
        self._earlier_run(folder, image, {
            "input_choice": recorded,
            "input_file": "sub-01/ses-1/anat/sub-01_ses-1_T1w.nii.gz"})
        (folder / "input_warnings.txt").write_text("old")

        status, _, _ = self._job("--skip-ants", "--ants-input", existing,
                                 "--method", "quick", session="1")

        self.assertEqual(status, 0)
        summary = json.loads((folder / "processing_summary.json").read_text())
        self.assertEqual(summary["input_choice"], recorded)
        self.assertEqual((folder / "input_warnings.txt").read_text(), "old")

    def test_usage_errors_of_input_choices(self):
        self._write_table(["yes"])
        bad = self.temp_dir / "bad.tsv"
        bad.write_text("not a table\n")
        skip = ["--skip-ants", "--ants-input", self.temp_dir, "--method", "quick"]
        for options in (["--input-choices", self.temp_dir / "none.tsv"],
                        ["--input-choices", bad],
                        ["--input-choices", self.table, *skip],
                        ["--input-choices", self.table, "--check-inputs"]):
            with self.subTest(options=options), self.assertRaises(SystemExit) as stop:
                self._job(*options)
            self.assertEqual(stop.exception.code, 2)

    def test_a_row_whose_ids_do_not_fit_its_file_stops_the_job(self):
        self._image("run-1", "01")
        padded = "sub-01/ses-01/anat/sub-01_ses-01_run-1_T1w.nii.gz"
        for participant, session, filename in (
                ("1", "ses-01", padded), ("sub-01", "", padded),
                ("sub-01", "n/a", padded), ("sub-01", "1", padded),
                ("sub-02", "n/a", "sub-03/anat/sub-03_T1w.nii.gz")):
            self.table.write_text(
                "participant_id\tsession_id\tfilename\tvoxel_size_mm\tflag\t"
                "default\tuse\treviewed\n"
                f"{participant}\t{session}\t{filename}\t\t\t\tno\tyes\n")
            with self.subTest(participant=participant, session=session), \
                    self.assertRaises(SystemExit) as stop:
                self._job("--input-choices", self.table, session="01")
            self.assertEqual(stop.exception.code, 2)

    def test_skip_ants_keeps_the_recorded_input_choice(self):
        image = self._image()
        existing = self.temp_dir / "existing"
        folder = existing / "sub-01"
        recorded = {"decided_by": "bulk", "flags": ["several_runs"],
                    "warnings": ["a warning"]}
        self._earlier_run(folder, image, {
            "input_choice": recorded,
            "input_file": "sub-01/anat/sub-01_T1w.nii.gz"})
        (folder / "input_warnings.txt").write_text("old")

        status, _, _ = self._job("--skip-ants", "--ants-input", existing,
                                 "--method", "quick")

        self.assertEqual(status, 0)
        summary = json.loads((folder / "processing_summary.json").read_text())
        self.assertEqual(summary["input_choice"], recorded)
        self.assertEqual((folder / "input_warnings.txt").read_text(), "old")


if __name__ == "__main__":
    unittest.main()
