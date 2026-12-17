import json
import shutil
from pathlib import Path

import pytest
import yaml

from qcp_density_operations import cli
from qcp_objects.objects.grids import molecular_isodensity_grid


WFN = Path(__file__).resolve().parent / "test_data" / "H2_HF_STO-3G.fchk"


@pytest.mark.parametrize("job", cli.JOBS)
def test_generate_job_template(tmp_path, monkeypatch, job):
    monkeypatch.chdir(tmp_path)
    cli.run([job])
    settings = yaml.safe_load((tmp_path / f"{job}.yml").read_text())
    assert settings == cli.JOBS[job].CONTROLLER.example()
    order = ("job", "job_targets", "job_execution", "density_evaluation", "output_file", "execute", "hardware")
    assert list(settings) == [key for key in order if key in settings]
    cli.JOBS[job].CONTROLLER.write_example("example.yml")
    assert list(yaml.safe_load(Path("example.yml").read_text())) == list(settings)
    assert set(settings["hardware"]) == {"threads", "memory_limit"}
    assert not settings["execute"]


def test_surface_job_runs_from_yaml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(WFN, tmp_path)
    cli.run([
        "ISODENS_SURF", "--wfn", WFN.name, "--grid-spacing", "0.4",
        "--threads", "1",
        "-o", "H2-surface.json",
    ])
    settings = yaml.safe_load(Path("ISODENS_SURF.yml").read_text())
    assert settings["density_evaluation"]["wave_function"] == WFN.name
    assert settings["job_targets"]["grid_spacing"] == 0.4
    assert not Path("H2-surface.json").exists()

    cli.run(["-c", "ISODENS_SURF.yml", "--execute"])
    mesh = molecular_isodensity_grid("H2-surface.json")
    assert len(mesh.vertices) > 0
    report = yaml.safe_load(Path("results.yml").read_text())
    usage = yaml.safe_load(Path("results_supp/ISODENS_SURF_resources.yml").read_text())
    assert usage["wall_seconds"] > 0
    assert usage["peak_rss_bytes"] > 0
    assert report["spacings"] == [0.4]
    assert report["isodensities"] == [0.001]


@pytest.mark.parametrize("name", ["ESP.yml", "ESP.yaml"])
def test_esp_argparse_overrides_one_range_separation_option(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    path = Path(name)
    path.write_text(yaml.safe_dump({
        "job": "ESP",
        "job_targets": {"range_separation": {"radius_bohr": 0.3, "density_order": 2}},
    }))
    cli.run(["-c", name, "--switch-iterations", "3", "--threads", "2"])
    settings = yaml.safe_load(path.read_text())
    profile = settings["job_targets"]["range_separation"]
    assert profile["radius_bohr"] == 0.3
    assert profile["density_order"] == 2
    assert profile["iterations"] == 3
    assert settings["hardware"]["threads"] == 2


def test_multipole_job_uses_qcp_objects(tmp_path, monkeypatch):
    from importlib import import_module

    monkeypatch.chdir(tmp_path)
    operation = import_module("qcp_objects.operations.calculate_esp_dmp")
    calls = []

    def calculate(multipoles, grid, ranks, ofile, *, results_file):
        calls.append((multipoles, grid, ranks, ofile))
        Path(ofile).write_text(json.dumps({"file": ofile}))
        Path(results_file).write_text("result: ok\n")

    monkeypatch.setattr(operation, "calculate_esp_dmp", calculate)
    Path("H2.mom").touch()
    Path("surface.json").touch()
    cli.run(["MUL_ESP", "--mom", "H2.mom", "--grid", "surface.json", "--ranks", "max1", "--execute"])
    assert calls == [("H2.mom", "surface.json", "max1", "test.map.json")]
    assert yaml.safe_load(Path("results.yml").read_text()) == {"result": "ok"}


@pytest.mark.parametrize("job", cli.JOBS)
def test_missing_inputs_rejected_before_monitoring(tmp_path, monkeypatch, job):
    monkeypatch.chdir(tmp_path)
    cli.run([job, "-c", "trial.yml", "--threads", "1"])
    with pytest.raises(ValueError, match="Provide"):
        cli.run(["-c", "trial.yml", "--execute"])
    assert not Path("results_supp/trial_resources.yml").exists()


def test_whole_job_monitor_writes_report_on_failure(tmp_path, monkeypatch):
    from qcp_global_utils.shell_processes.resource_report import ProcessResourceUsage

    monkeypatch.chdir(tmp_path)
    Path("weights.json").write_text("invalid JSON")
    cli.run(["KLD", "-c", "trial.yml", "--wfn", str(WFN), "--part", "weights.json"])
    report = Path("results_supp/trial_resources.yml")
    assert not report.exists()
    with pytest.raises(ValueError, match="Expecting value"):
        cli.run(["-c", "trial.yml", "--execute"])
    usage = ProcessResourceUsage.model_validate(yaml.safe_load(report.read_text()))
    assert usage.samples >= 2
    assert usage.peak_rss_bytes > 0
