import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from qcp_density_operations import __version__, cli
from qcp_density_operations.eval_KLD.KLD_controller import KLD_controller
from qcp_density_operations.eval_KLD.eval_KLD import KLDResult


FIXTURES = Path(__file__).resolve().parent
WFN = FIXTURES / "SP_PBE0_aug-cc-pvtz_h2o.fchk"
PART = FIXTURES / "solution.json"


def run_cli(cwd, *args, check=True):
    return subprocess.run(
        [sys.executable, "-m", "qcp_density_operations", *args], cwd=cwd, text=True, capture_output=True, check=check
    )


def test_execute_configures_and_executes_water_job(tmp_path):
    run_cli(tmp_path, "kld", "--wfn", WFN, f"--part={PART}", "--execute")

    settings = yaml.safe_load((tmp_path / "KLD.yml").read_text())
    assert settings["job"] == "KLD"
    assert (tmp_path / settings["density_evaluation"]["wave_function"]).resolve() == WFN
    assert (tmp_path / settings["job_targets"]["stockholder_weights"]).resolve() == PART
    assert settings["execute"] is False
    data = yaml.safe_load((tmp_path / settings["output_file"]).read_text())
    result = KLDResult.model_validate(data)
    assert result.timings["job_imports"] > 0
    # Density evaluators can round different low-density samples to zero.
    assert result.kld_global == pytest.approx(0.03754337858603542, abs=5e-8)
    from qcp_global_utils.shell_processes.resource_report import ProcessResourceUsage
    assert ProcessResourceUsage.model_validate(result.resource_usage).model_dump() == result.resource_usage
    assert result.resource_usage["peak_rss_bytes"] > 0
    assert result.resource_usage["wall_seconds"] > 0


def test_configure_then_execute_from_yaml(tmp_path):
    config_dir = tmp_path / "job"
    config_dir.mkdir()
    config = config_dir / "water.yml"
    run_cli(tmp_path, "Kld", "--wfn", WFN, "--part", PART, "--config", config)
    assert list(config_dir.iterdir()) == [config]

    settings = yaml.safe_load(config.read_text())
    settings.update(
        job="kLd", execute=True, output_file="water-result.yml",
    )
    settings["job_targets"]["grid"] = {"radial": {"scheme": "becke", "points": 35, "scale": 1.5, "rmin": 0,
                         "quadrature": "gauss-legendre"},
              "angular": {"scheme": "pruned", "preset": "coarse"}, "rotate": 37}
    config.write_text(yaml.safe_dump(settings))
    run_cli(tmp_path, "-c", config)

    result = KLDResult.model_validate(yaml.safe_load((config_dir / "water-result.yml").read_text()))
    # Density evaluators can round different low-density samples to zero.
    assert result.kld_global == pytest.approx(0.037512835603028455, abs=5e-8)


def test_save_and_replay_density(tmp_path):
    run_cli(tmp_path, "KLD", "--wfn", WFN, "--part", PART, "--save-density", "water-density.npz", "--execute")
    config = tmp_path / "KLD.yml"
    settings = yaml.safe_load(config.read_text())
    result_file = tmp_path / settings["output_file"]
    result = KLDResult.model_validate(yaml.safe_load(result_file.read_text()))
    settings["execute"] = True
    settings["density_evaluation"] = {"density_file": "water-density.npz"}
    config.write_text(yaml.safe_dump(settings))
    run_cli(tmp_path, "-c", config)
    replay = KLDResult.model_validate(yaml.safe_load(result_file.read_text()))
    assert replay.kld_global == pytest.approx(result.kld_global)


def test_no_arguments_lists_job_keywords(tmp_path):
    result = run_cli(tmp_path)
    assert "Available job keywords" in result.stdout
    assert "KLD" in result.stdout
    assert "Kullback-Leibler divergence" in result.stdout
    job_help = run_cli(tmp_path, "KLD", "--help")
    assert "--wfn <fchk_file>" in job_help.stdout
    assert "--part <stockholder_weight_file>" in job_help.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("relative_path", ["KLD.yml", "jobs/draft job.yml", "../draft job.yml"])
def test_par_returns_controller_and_main_writes_template(tmp_path, capsys, monkeypatch, relative_path):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    path = (work / relative_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    conf = cli.par(["KLD", "-c", str(path)])
    assert isinstance(conf, KLD_controller)
    assert Path(conf.file_path) == path
    assert not path.exists()

    cli.run_job(conf)
    assert yaml.safe_load(path.read_text()) == KLD_controller.example()
    output = capsys.readouterr().out.splitlines()
    assert f"Wrote configuration to {relative_path}" in output
    assert f"To execute this job, run qcp_dens -c {shlex.quote(relative_path)} --execute" in output


def test_main_loads_partial_yaml_using_controller_defaults(tmp_path, monkeypatch):
    monkeypatch.setattr(KLD_controller, "__default_values__", {"output_file": "custom.yml"})
    path = tmp_path / "job.yml"
    path.write_text(yaml.safe_dump({"job": "KLD", "wave_function": str(WFN)}))

    config = cli.par(["-c", str(path)])
    assert config == path
    cli.run_job(config)
    settings = yaml.safe_load(path.read_text())
    expected = KLD_controller.default_kwargs()
    expected["density_evaluation"]["wave_function"] = str(WFN)
    assert settings == expected
    assert settings["output_file"] == "custom.yml"
    assert settings["job_targets"]["stockholder_weights"] == "<stockholder_weight_file>"


def test_saved_config_requires_a_job(tmp_path):
    path = tmp_path / "job.yml"
    path.write_text("execute: false\n")
    with pytest.raises(ValueError, match="Missing job"):
        cli.run_job(path)


def test_main_selects_controller_from_yaml_job(tmp_path):
    path = tmp_path / "job.yml"
    path.write_text("job: unsupported\n")
    with pytest.raises(ValueError, match="Unknown job 'unsupported'"):
        cli.run_job(str(path))
    assert path.read_text() == "job: unsupported\n"


def test_template_can_be_read_and_filled_incrementally(tmp_path):
    config = tmp_path / "KLD.yml"
    run_cli(tmp_path, "KLD")
    settings = yaml.safe_load(config.read_text())
    assert settings == KLD_controller.example()
    assert settings["density_evaluation"]["wave_function"] == "<fchk_file>"
    assert settings["job_targets"]["stockholder_weights"] == "<stockholder_weight_file>"

    failed = run_cli(tmp_path, "--config", config, "--execute", check=False)
    assert failed.returncode == 2
    assert "Provide wave_function or density_file, stockholder_weights" in failed.stderr
    assert not (tmp_path / settings["output_file"]).exists()

    run_cli(tmp_path, "kld", "--wfn", WFN)
    settings = yaml.safe_load(config.read_text())
    assert (tmp_path / settings["density_evaluation"]["wave_function"]).resolve() == WFN
    assert settings["job_targets"]["stockholder_weights"] == "<stockholder_weight_file>"
    run_cli(tmp_path, "KLD", "--part", PART)
    saved = config.read_text()
    assert (tmp_path / yaml.safe_load(saved)["job_targets"]["stockholder_weights"]).resolve() == PART
    run_cli(tmp_path, "--config", config)
    assert config.read_text() == saved
    assert not (tmp_path / settings["output_file"]).exists()


def test_explicit_placeholder_is_preserved_in_another_directory(tmp_path):
    job_dir = tmp_path / "jobs"
    job_dir.mkdir()
    config = job_dir / "draft.yml"
    run_cli(tmp_path, "KLD", "-c", config, "--part", "<placeholder>")
    settings = yaml.safe_load(config.read_text())
    expected = KLD_controller.example()
    expected["job_targets"]["stockholder_weights"] = "<placeholder>"
    assert settings == expected
    run_cli(tmp_path, "-c", config)
    assert list(job_dir.iterdir()) == [config]

    settings["execute"] = True
    config.write_text(yaml.safe_dump(settings))
    failed = run_cli(tmp_path, "-c", config, check=False)
    assert failed.returncode == 2
    assert "Provide wave_function or density_file, stockholder_weights" in failed.stderr
    assert list(job_dir.iterdir()) == [config]


@pytest.mark.parametrize("args", [["unknown-job"], ["-c", "missing.yml"], ["KLD", "--wfn", "missing.fchk"]])
def test_rejects_unknown_job_or_missing_files(tmp_path, args):
    result = run_cli(tmp_path, *args, check=False)
    assert result.returncode == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("keyword", [[], ["KLD"], ["isodens_surf"], ["ESP"], ["mul_esp"], ["export"]])
def test_version_reports_package_and_version(tmp_path, keyword):
    result = run_cli(tmp_path, *keyword, "--version")
    assert result.stdout.strip() == f"qcp_density_operations {__version__}"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("keyword, option", [
    ("ISODENS_SURF", "--iso-density"), ("ESP", "--surf"),
    ("MUL_ESP", "--mom"), ("EXPORT", "--env-file"),
])
def test_workflows_are_listed_and_have_help(tmp_path, keyword, option):
    assert keyword in run_cli(tmp_path, "--help").stdout
    assert option in run_cli(tmp_path, keyword.lower(), "--help").stdout
    assert not list(tmp_path.iterdir())


def test_hardware_and_kernel_overrides_roundtrip(tmp_path):
    run_cli(tmp_path, "kld", "--threads", "4", "--workers", "2", "--tile-size", "512",
            "--memory-limit", "8g")
    run_cli(tmp_path, "kld", "--threads", "6")
    settings = yaml.safe_load((tmp_path / "KLD.yml").read_text())
    assert settings["hardware"] == {"threads": 6, "memory_limit": "8G"}
    assert settings["job_execution"]["workers"] == 2
    assert settings["job_execution"]["tile_size"] == 512
