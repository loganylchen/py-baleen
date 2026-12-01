"""Tests for baleen CLI module."""

import argparse
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

# Import CLI functions
from baleen.cli import (
    _add_aggregate_args,
    _add_run_args,
    _cmd_aggregate,
    _cmd_run,
    _validate_input_files,
    main,
)


@pytest.fixture
def sample_args_run():
    """Create sample args for the 'run' sub-command."""
    args = argparse.Namespace(
        native_bam="native.bam",
        native_fastq="native.fq.gz",
        native_blow5="native.blow5",
        ivt_bam="ivt.bam",
        ivt_fastq="ivt.fq.gz",
        ivt_blow5="ivt.blow5",
        ref="ref.fa",
        output_dir="test_output",
        padding=0,
        min_depth=15,
        depth_mode="read_count",
        min_mapq=0,
        cuda=None,
        no_cuda=False,
        hmm_params=None,
        no_hmm=False,
        no_rna=False,
        kmer_model=None,
        threads=1,
        no_primary_only=False,
        keep_temp=False,
        no_read_bam=True,
        target=None,
        keep_intermediate=False,
        f5c_threads=None,
        gpu_memory_limit=None,
        no_subsample=False,
        subsample_n=300,
        legacy_scoring=False,
        mod_threshold=0.9,
        resume=False,
        no_read_intersection=False,
        signal_backend="krill",
        chemistry="auto",
        align_threads=None,
        read_model="auto",
    )
    return args


@pytest.fixture
def sample_args_aggregate():
    """Create sample args for the 'aggregate' sub-command."""
    args = argparse.Namespace(
        input="pipeline_results.pkl",
        output="sites.tsv",
        score_field="p_mod_hmm",
        hmm_params=None,
        no_read_bam=True,
        ref=None,
        legacy_scoring=False,
        mod_threshold=0.9,
    )
    return args


class TestValidateInputFiles:
    """Tests for _validate_input_files function."""

    def test_all_files_exist(self, sample_args_run, tmp_path):
        """Test validation passes when all files exist."""
        # Create all required files and update args to use tmp_path
        for attr in ["native_bam", "native_fastq", "native_blow5", "ivt_bam", "ivt_fastq", "ivt_blow5", "ref"]:
            path = tmp_path / getattr(sample_args_run, attr)
            path.touch()
            setattr(sample_args_run, attr, str(path))

        # Should not raise
        _validate_input_files(sample_args_run)

    def test_missing_native_bam(self, sample_args_run):
        """Test validation fails when native_bam is missing."""
        with pytest.raises(SystemExit) as exc_info:
            _validate_input_files(sample_args_run)
        assert "file not found" in str(exc_info.value)

    def test_krill_does_not_need_fastq(self, sample_args_run, tmp_path):
        sample_args_run.native_fastq = None
        sample_args_run.ivt_fastq = None
        for attr in ["native_bam", "native_blow5", "ivt_bam", "ivt_blow5", "ref"]:
            path = tmp_path / getattr(sample_args_run, attr)
            path.touch()
            setattr(sample_args_run, attr, str(path))
        _validate_input_files(sample_args_run)  # no error

    def test_f5c_requires_fastq(self, sample_args_run):
        sample_args_run.signal_backend = "f5c"
        sample_args_run.native_fastq = None
        with pytest.raises(SystemExit, match="--native-fastq is required"):
            _validate_input_files(sample_args_run)

    def test_krill_rejects_f5c_options(self, sample_args_run):
        sample_args_run.kmer_model = "r9.4_70bps.u_to_t_rna.5mer.template.model"
        with pytest.raises(SystemExit, match="f5c options"):
            _validate_input_files(sample_args_run)

    def test_missing_ivt_blow5(self, sample_args_run, tmp_path):
        """Test validation fails when ivt_blow5 is missing."""
        # Create some files (in tmp_path, not the working directory) but not ivt_blow5
        for attr in ["native_bam", "native_fastq", "native_blow5", "ivt_bam", "ivt_fastq", "ivt_blow5", "ref"]:
            path = tmp_path / getattr(sample_args_run, attr)
            if attr != "ivt_blow5":
                path.touch()
            setattr(sample_args_run, attr, str(path))

        with pytest.raises(SystemExit) as exc_info:
            _validate_input_files(sample_args_run)
        assert "ivt.blow5" in str(exc_info.value)


class TestAddRunArgs:
    """Tests for _add_run_args function."""

    def test_fastq_optional(self):
        parser = argparse.ArgumentParser()
        _add_run_args(parser)
        args = parser.parse_args([
            "--native-bam", "n.bam", "--native-blow5", "n.blow5",
            "--ivt-bam", "i.bam", "--ivt-blow5", "i.blow5", "--ref", "r.fa",
            "--signal-backend", "f5c", "--chemistry", "rna004", "--align-threads", "3",
        ])
        assert args.native_fastq is None and args.ivt_fastq is None
        assert (args.signal_backend, args.chemistry, args.align_threads) == ("f5c", "rna004", 3)

    def test_adds_required_arguments(self):
        """Test that all required arguments are added."""
        parser = argparse.ArgumentParser()
        _add_run_args(parser)

        # Test parsing with required args
        args = parser.parse_args(
            [
                "--native-bam", "n.bam",
                "--native-fastq", "n.fq",
                "--native-blow5", "n.blow5",
                "--ivt-bam", "i.bam",
                "--ivt-fastq", "i.fq",
                "--ivt-blow5", "i.blow5",
                "--ref", "r.fa",
            ]
        )

        assert args.native_bam == "n.bam"
        assert args.ref == "r.fa"
        assert args.signal_backend == "krill"  # default
        assert args.chemistry == "auto"  # default
        assert args.align_threads is None
        assert args.read_model == "auto"  # default
        assert args.min_depth == 15  # default
        assert args.depth_mode == "read_count"  # default
        assert args.cuda is None
        assert args.no_cuda is False

    def test_cuda_device_spec(self):
        """Test that --cuda accepts device specs."""
        parser = argparse.ArgumentParser()
        _add_run_args(parser)

        # --cuda with no value → const "all"
        args = parser.parse_args([
            "--cuda",
            "--native-bam", "n.bam", "--native-fastq", "n.fq",
            "--native-blow5", "n.blow5", "--ivt-bam", "i.bam",
            "--ivt-fastq", "i.fq", "--ivt-blow5", "i.blow5",
            "--ref", "r.fa",
        ])
        assert args.cuda == "all"

        # --cuda 0,1 → "0,1"
        args = parser.parse_args([
            "--cuda", "0,1",
            "--native-bam", "n.bam", "--native-fastq", "n.fq",
            "--native-blow5", "n.blow5", "--ivt-bam", "i.bam",
            "--ivt-fastq", "i.fq", "--ivt-blow5", "i.blow5",
            "--ref", "r.fa",
        ])
        assert args.cuda == "0,1"


class TestAddAggregateArgs:
    """Tests for _add_aggregate_args function."""

    def test_adds_aggregate_arguments(self):
        """Test that aggregate arguments are added correctly."""
        parser = argparse.ArgumentParser()
        _add_aggregate_args(parser)

        args = parser.parse_args(["-i", "in.pkl", "-o", "out.tsv"])

        assert args.input == "in.pkl"
        assert args.output == "out.tsv"
        assert args.score_field == "p_mod_hmm"  # default

    def test_score_field_choices(self):
        """Test that score_field accepts valid choices."""
        parser = argparse.ArgumentParser()
        _add_aggregate_args(parser)

        for field in ["p_mod_hmm", "p_mod_knn", "p_mod_raw"]:
            args = parser.parse_args(["-i", "in.pkl", "-o", "out.tsv", "--score-field", field])
            assert args.score_field == field

    def test_score_field_invalid_choice(self):
        """Test that invalid score_field is rejected."""
        parser = argparse.ArgumentParser()
        _add_aggregate_args(parser)

        with pytest.raises(SystemExit):
            parser.parse_args(["-i", "in.pkl", "-o", "out.tsv", "--score-field", "invalid"])


class TestCmdRun:
    """Tests for _cmd_run function."""

    @patch("baleen.cli.run_pipeline_streaming")
    @patch("baleen.cli._validate_input_files")
    def test_run_args_forwarded_correctly(
        self,
        mock_validate,
        mock_pipeline,
        sample_args_run,
        tmp_path,
    ):
        """Test that args are forwarded correctly to run_pipeline_streaming."""
        sample_args_run.output_dir = str(tmp_path)

        # Mock the streaming pipeline to return new (output_paths, metadata) shape
        mock_pipeline.return_value = (
            {
                "site_tsv": tmp_path / "site_results.tsv",
                "read_bam": None,
                "per_contig_dir": None,
                "n_total_sites": 0,
                "n_significant": 0,
            },
            Mock(),
        )

        _cmd_run(sample_args_run)

        # Verify run_pipeline_streaming was called with correct args
        mock_pipeline.assert_called_once()
        call_kwargs = mock_pipeline.call_args[1]

        assert call_kwargs["native_bam"] == sample_args_run.native_bam
        assert call_kwargs["ref_fasta"] == sample_args_run.ref
        assert call_kwargs["min_depth"] == sample_args_run.min_depth
        assert call_kwargs["depth_mode"] == sample_args_run.depth_mode
        assert call_kwargs["padding"] == sample_args_run.padding
        assert call_kwargs["min_mapq"] == sample_args_run.min_mapq
        assert call_kwargs["signal_backend"] == "krill"
        assert call_kwargs["chemistry"] == "auto"
        assert call_kwargs["align_threads"] is None
        assert call_kwargs["read_model"] == "auto"

    @patch("baleen.cli.run_pipeline_streaming")
    @patch("baleen.cli._validate_input_files")
    def test_run_creates_output_dir(
        self,
        mock_validate,
        mock_pipeline,
        sample_args_run,
        tmp_path,
    ):
        """Test that output directory is created if it doesn't exist."""
        output_path = tmp_path / "new_output"
        sample_args_run.output_dir = str(output_path)

        mock_pipeline.return_value = (
            {
                "site_tsv": output_path / "site_results.tsv",
                "read_bam": None,
                "per_contig_dir": None,
                "n_total_sites": 0,
                "n_significant": 0,
            },
            Mock(),
        )

        _cmd_run(sample_args_run)

        assert output_path.exists()
        assert output_path.is_dir()

    @patch("baleen.cli.run_pipeline_streaming")
    @patch("baleen.cli._validate_input_files")
    def test_run_cuda_flag_handling(
        self,
        mock_validate,
        mock_pipeline,
        sample_args_run,
        tmp_path,
    ):
        """Test that CUDA flag is handled correctly."""
        sample_args_run.output_dir = str(tmp_path)
        sample_args_run.cuda = "0"
        sample_args_run.no_cuda = False

        mock_pipeline.return_value = (
            {
                "site_tsv": tmp_path / "site_results.tsv",
                "read_bam": None,
                "per_contig_dir": None,
                "n_total_sites": 0,
                "n_significant": 0,
            },
            Mock(),
        )

        _cmd_run(sample_args_run)

        call_kwargs = mock_pipeline.call_args[1]
        assert call_kwargs["cuda_devices"] == [0]


class TestCmdAggregate:
    """Tests for _cmd_aggregate function."""

    @patch("baleen.cli.load_results")
    @patch("baleen.cli.compute_sequential_modification_probabilities")
    @patch("baleen.cli.aggregate_all")
    @patch("baleen.cli.write_site_tsv")
    def test_aggregate_with_valid_input(
        self, mock_write, mock_agg, mock_hmm, mock_load, sample_args_aggregate, tmp_path
    ):
        """Test aggregate command with valid input."""
        # Create mock results
        from baleen.eventalign import ContigModificationResult

        mock_result = Mock(spec=ContigModificationResult)
        mock_results = {"chr1": mock_result}
        mock_load.return_value = mock_results

        mock_hmm.return_value = Mock()
        mock_agg.return_value = []
        mock_write.return_value = None

        _cmd_aggregate(sample_args_aggregate)

        # Verify load_results was called
        mock_load.assert_called_once_with(sample_args_aggregate.input)

        # Verify write_site_tsv was called
        mock_write.assert_called_once()


class TestMain:
    """Tests for main function."""

    @patch("sys.argv", ["baleen", "--help"])
    def test_main_help(self, capsys):
        """Test that --help exits successfully."""
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 0

    def test_main_no_args(self, capsys):
        """Test that main with no args prints help."""
        with patch("sys.argv", ["baleen"]):
            with pytest.raises(SystemExit):
                main()
        captured = capsys.readouterr()
        # Should contain usage information
        output = (captured.err + captured.out).lower()
        assert "usage:" in output

    def test_failed_contigs_give_exit_code_1(self, sample_args_run, tmp_path):
        from baleen.eventalign import ContigFailuresError

        sample_args_run.output_dir = str(tmp_path / "out")
        with patch("baleen.cli._validate_input_files"), \
             patch("baleen.cli.run_pipeline_streaming", side_effect=ContigFailuresError(["c2"], "1 of 4 contig(s) failed")):
            with pytest.raises(SystemExit) as exit_info:
                _cmd_run(sample_args_run)
        assert exit_info.value.code == 1

    @patch("baleen.cli._cmd_run")
    def test_main_dispatches_run(self, mock_cmd_run):
        """Test that main dispatches to run sub-command."""
        with patch(
            "sys.argv",
            [
                "baleen",
                "run",
                "--native-bam",
                "n.bam",
                "--native-fastq",
                "n.fq",
                "--native-blow5",
                "n.blow5",
                "--ivt-bam",
                "i.bam",
                "--ivt-fastq",
                "i.fq",
                "--ivt-blow5",
                "i.blow5",
                "--ref",
                "r.fa",
            ],
        ):
            main()
        mock_cmd_run.assert_called_once()

    @patch("baleen.cli._cmd_aggregate")
    def test_main_dispatches_aggregate(self, mock_cmd_agg):
        """Test that main dispatches to aggregate sub-command."""
        with patch("sys.argv", ["baleen", "aggregate", "-i", "in.pkl", "-o", "out.tsv"]):
            main()
        mock_cmd_agg.assert_called_once()
