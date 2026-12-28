import json
import lzma
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from qcp_density_operations import cli
from qcp_objects.objects.grids import IsodensitySurface, interaction_map, molecular_isodensity_grid


WFN = Path(__file__).resolve().parent / "test_data" / "H2_HF_STO-3G.fchk"


@pytest.mark.parametrize("keyword", ["--version", "--help", *cli.JOBS])
def test_dispatch_loads_only_requested_job(tmp_path, keyword):
    # Inspect a fresh interpreter so other tests cannot mask eager imports.
    code = """
import sys
from qcp_density_operations import cli
keyword = sys.argv[1]
try:
    cli.run([keyword])
except SystemExit as result:
    assert result.code == 0
for name, (path, _) in cli.JOBS.items():
    assert ('qcp_density_operations' + path in sys.modules) == (name == keyword)
assert not {'scipy', 'grid', 'sympy', 'skimage', 'qcp_objects.objects.grids'} & sys.modules.keys()
if keyword.startswith('--'):
    assert 'numpy' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code, keyword], cwd=tmp_path, check=True)


def test_fast_access_mesh_and_esp(tmp_path, monkeypatch):
    from qcp_objects.objects.grids import TriangulatedSurface
    from qcp_objects.objects.surface_files import read_surface_file

    # A new mesh keeps topology and weights without writing a full JSON contour.
    monkeypatch.chdir(tmp_path)
    cli.run(["ISODENS_SURF", "--wfn", str(WFN), "--grid-spacing", "0.5",
             "--threads", "1", "--execute", "-o", "mesh.npz"])
    imports = yaml.safe_load(Path("results_supp/ISODENS_SURF_resources.yml").read_text())["import_timings"]
    assert imports["job_imports"] > 0 and imports["worker_imports"] > 0
    assert not list(tmp_path.glob("*.json*"))
    mesh = TriangulatedSurface("mesh.npz")
    assert mesh.closed_topology() == (1, 0)
    assert "values" not in read_surface_file("mesh.npz")

    # Convert in either direction without overwriting a source or a previous conversion.
    cli.run(["fast_access_file", "mesh.npz"])
    assert TriangulatedSurface("mesh.json.xz").weights_sha256 == mesh.weights_sha256
    with pytest.raises(SystemExit):
        cli.run(["fast_access_file", "mesh.json.xz"])
    potential = mesh.provide_scalars(np.arange(len(mesh.vertices), dtype=float), "kJ/mol")
    potential.to_values_file("values.json.xz")
    cli.run(["fast_access_file", "values.json.xz"])
    cli.run(["fast_access_file", "values.npz", "-o", "copy.json"])
    assert read_surface_file("values.json.xz") == read_surface_file("copy.json")


@pytest.mark.parametrize("job", cli.JOBS)
def test_generate_job_template(tmp_path, monkeypatch, job):
    monkeypatch.chdir(tmp_path)
    cli.run([job])
    settings = yaml.safe_load((tmp_path / f"{job}.yml").read_text())
    controller = cli.job_definition(job).CONTROLLER
    assert settings == controller.example()
    order = ("job", "job_targets", "job_execution", "density_evaluation", "output", "output_file", "execute", "hardware")
    assert list(settings) == [key for key in order if key in settings]
    controller.write_example("example.yml")
    assert list(yaml.safe_load(Path("example.yml").read_text())) == list(settings)
    assert set(settings["hardware"]) == {"threads", "memory_limit"}
    assert not settings["execute"]

    if job in ("ESP", "KLD"):
        assert settings["density_evaluation"]["engine"] == "fortran"
        assert settings["density_evaluation"]["tile_size"] == 8192

    # The generated surface recipe uses a percentage and can explicitly disable refinement.
    if job == "ISODENS_SURF":
        assert settings["job_targets"]["refinement_tol_perc"] == 0.01
        assert settings["job_targets"]["expected_bodies"] == 1
        assert settings["job_targets"]["expected_genus"] is None
        assert cli.par([job, "--expected-bodies", "any"]).job_targets.expected_bodies is None
        cli.run([job, "--no-refinement"])
        disabled = yaml.safe_load(Path("ISODENS_SURF.yml").read_text())
        assert disabled["job_targets"]["refinement_tol_perc"] is None


@pytest.mark.parametrize("job", ["ISODENS_SURF", "ESP", "KLD", "DMP"])
def test_density_engine_and_tile_size_migrate_and_override(tmp_path, monkeypatch, job):
    monkeypatch.chdir(tmp_path)
    path = Path(f"{job}.yml")
    path.write_text(yaml.safe_dump({"job": job, "density_evaluation": {"backend": "native", "batch_size": 17}}))
    options = cli.load_controller(path).density_evaluation
    assert options.evaluator_options(2) == {"backend": "native", "batch_size": 17, "max_threads": 2}
    flags = ["--engine", "gbasis", "--tile-size", "13"] if job == "ISODENS_SURF" else [
        "--density-engine", "gbasis", "--density-tile-size", "13", "--engine", "fortran", "--tile-size", "19"]
    cli.run(["-c", str(path), *flags])
    saved = yaml.safe_load(path.read_text())
    density = saved["density_evaluation"]
    assert (density["engine"], density["tile_size"]) == ("gbasis", 13)
    assert "backend" not in density and "batch_size" not in density
    if job != "ISODENS_SURF":
        assert saved["job_execution"]["tile_size"] == 19


@pytest.mark.parametrize("job", ["KLD", "DMP", "ESP", "MUL_ESP"])
def test_python_engine_from_saved_config(tmp_path, monkeypatch, job):
    monkeypatch.chdir(tmp_path)
    cli.run([job, "--engine", "python"])
    saved = cli.load_controller(Path(f"{job}.yml"))
    assert saved.job_execution.engine == "python"


@pytest.mark.parametrize("name", ["H2-surface.json", "H2-surface.json.xz"])
def test_surface_job_runs_from_yaml(tmp_path, monkeypatch, name):
    monkeypatch.chdir(tmp_path)
    shutil.copy(WFN, tmp_path)
    cli.run([
        "ISODENS_SURF", "--wfn", WFN.name, "--grid-spacing", "0.4",
        "--cube-subdivision-levels", "0", "--refinement-tol-perc", "0.1", "--threads", "1",
        "-o", name,
    ])
    settings = yaml.safe_load(Path("ISODENS_SURF.yml").read_text())
    assert settings["density_evaluation"]["wave_function"] == WFN.name
    assert settings["job_targets"]["refinement_tol_perc"] == 0.1
    assert settings["job_targets"]["grid_spacing"] == 0.4
    assert settings["job_execution"]["cube_subdivision_levels"] == 0
    assert "density_cache" not in settings["job_execution"]
    assert "density_cache" not in settings["density_evaluation"]
    # Previously generated templates included this unused setting.
    settings["job_execution"]["density_cache"] = None
    Path("ISODENS_SURF.yml").write_text(yaml.safe_dump(settings))
    assert not Path(name).exists()

    cli.run(["-c", "ISODENS_SURF.yml", "--execute"])
    contour = IsodensitySurface(name)
    mesh = contour.get_triangulated_surf()
    assert mesh.check_if_closed()

    # Evaluate the density independently at every vertex using the requested percent bound.
    from qcp_density_operations.density_eval import DensityEvaluator
    from qcp_density_operations.objects.density_grid import load_molecule

    targets = settings["job_targets"]
    density = DensityEvaluator(load_molecule(str(WFN)), max_threads=1).evaluate(mesh.vertices)
    np.testing.assert_allclose(contour.values, density, rtol=1e-12, atol=0)
    assert contour.density_units == "e/bohr^3"
    assert np.max(np.abs(density - targets["iso_density"])) <= targets["iso_density"] * targets["refinement_tol_perc"] / 100

    opener = lzma.open if name.endswith(".xz") else open
    with opener(name, "rt") as stream:
        saved = json.load(stream)
    assert saved["grid_points_sha256"] == mesh.grid_points_sha256
    assert saved["triangles_sha256"] == mesh.triangles_sha256
    report = yaml.safe_load(Path("results.yml").read_text())

    # Reconstruct an actual worker ESP and compare every vertex to a unit point charge.
    from qcp_global_utils.environment.file_handling import dump_content_to_file, load_json_or_yaml
    from qcp_objects.config.units import Unit, conversion_factor

    moments = dict(atom_types=[1], atom_coordinates=[[0, 0, 0]], spherical_moments=[{"mon": [1.0]}])
    dump_content_to_file(moments, "moments.json")
    output = "esp_values.json.xz" if name.endswith(".xz") else "esp_values.json"
    cli.run(["MUL_ESP", "--mom", "moments.json", "--grid", name, "-o", output, "--execute"])
    payload = load_json_or_yaml(output)
    assert {"vertices", "faces", "_weights", "values"}.isdisjoint(payload)
    restored = interaction_map.from_values_file(output, mesh)
    assert restored.energy_units == "kJ/mol"
    expected = conversion_factor(Unit.HARTREE, Unit.KJ_MOL) / np.linalg.norm(mesh.vertices, axis=1)
    np.testing.assert_allclose(restored.scalars, expected, rtol=1e-12)
    usage = yaml.safe_load(Path("results_supp/ISODENS_SURF_resources.yml").read_text())
    assert usage["wall_seconds"] > 0
    assert usage["import_timings"]["job_imports"] == report["wall_seconds"]["job_imports"] > 0
    assert usage["peak_rss_bytes"] > 0
    assert report["spacings"] == [0.4]
    assert report["isodensities"] == [0.001]
    entry, = report["surfaces"]
    assert entry["file"] == name
    assert entry["num_vertices"] == len(mesh.vertices)
    assert entry["num_faces"] == len(mesh.faces)
    assert entry["num_bodies"] == saved["meta"]["num_bodies"] == contour.meta.num_bodies == 1
    assert entry["genus"] == saved["meta"]["genus"] == contour.meta.genus == 0
    assert report["wall_seconds"]["total"] >= report["wall_seconds"]["Load molecule"] > 0


def test_surface_target_overrides(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("ISODENS_SURF.yml")
    path.write_text("job: ISODENS_SURF\njob_targets:\n  bodies: 2\n  expected_genus: 0\n")
    assert cli.load_controller(path).job_targets.expected_bodies == 2

    # Legacy names are normalized before applying overrides.
    cli.run(["-c", str(path), "--bodies", "1", "--expected-genus", "any"])
    targets = yaml.safe_load(path.read_text())["job_targets"]
    assert "bodies" not in targets
    assert (targets["expected_bodies"], targets["expected_genus"]) == (1, None)


@pytest.mark.parametrize("target, invalid", [
    ("expected_bodies", [1, 0]), ("expected_genus", -1), ("expected_genus", []),
    ("expected_genus", [True]), ("expected_bodies", 1.5),
])
def test_surface_invalid_targets(target, invalid):
    from qcp_density_operations.calc_IsoDensSurf.surface_job import SurfaceTargets

    with pytest.raises(ValueError, match=target):
        SurfaceTargets(**{target: invalid})


def test_surface_multiple_allowed_counts(tmp_path, monkeypatch):
    from qcp_density_operations.density_eval import DensityEvaluator

    # Two disconnected spheres must be reported as two surfaces of total genus zero.
    def two_spheres(self, points):
        x, y, z = points.T
        return np.exp(-8 * ((np.abs(x) - 1.8)**2 + y**2 + z**2))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(DensityEvaluator, "evaluate", two_spheres)
    cli.run(["ISODENS_SURF", "--wfn", str(WFN), "--expected-bodies", "1,2", "--expected-genus", "0,3",
             "--grid-spacing", "0.2", "--iso-density", "0.01", "-o", "pair.json"])
    path = Path("ISODENS_SURF.yml")
    targets = yaml.safe_load(path.read_text())["job_targets"]
    assert targets["expected_bodies"] == [1, 2]
    assert targets["expected_genus"] == [0, 3]

    cli.run(["-c", str(path), "--execute"])
    entry, = yaml.safe_load(Path("results.yml").read_text())["surfaces"]
    mesh = IsodensitySurface("pair.json")
    assert entry["num_bodies"] == mesh.meta.num_bodies == 2
    assert entry["genus"] == mesh.meta.genus == 0


@pytest.mark.parametrize("flag, value, message", [
    ("--expected-bodies", "2", "expected 2 closed surfaces, found 1"),
    ("--expected-genus", "1,3", r"expected total genus \[1, 3\], found 0"),
])
def test_surface_job_warns_on_unexpected_topology(tmp_path, monkeypatch, flag, value, message):
    monkeypatch.chdir(tmp_path)
    with pytest.warns(UserWarning, match=message):
        cli.run(["ISODENS_SURF", "--wfn", str(WFN), flag, value,
                 "--grid-spacing", "0.4", "-o", "surface.json", "--execute"])
    entry, = yaml.safe_load(Path("results.yml").read_text())["surfaces"]
    mesh = IsodensitySurface("surface.json")
    assert (entry["num_bodies"], entry["genus"]) == mesh.closed_topology() == (1, 0)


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


@pytest.mark.parametrize("engine", ["fortran", "qcp_objects"])
def test_multipole_output_selection(tmp_path, monkeypatch, engine):
    monkeypatch.chdir(tmp_path)
    Path("moments.json").write_text(json.dumps(dict(atom_types=[1], atom_coordinates=[[0, 0, 0]],
                                                   spherical_moments=[{"mon": [1.0]}])))
    Path("surface.json").write_text(json.dumps(dict(vertices=[[1, 0, 0], [0, 2, 0], [0, 0, 4]],
                                                   faces=[[0, 1, 2]], length_units="BOHR")))
    args = ["MUL_ESP", "--mom", "moments.json", "--grid", "surface.json", "--engine", engine, "--execute"]
    cli.run([*args, "-o", "trial.map.npz", "--no-store-map"])
    report = yaml.safe_load(Path("results.yml").read_text())
    assert set(report["files"]) == {"statistics"}
    assert Path(report["files"]["statistics"]).is_file()
    assert not list(tmp_path.glob("*.npz"))

    # An explicit CLI format replaces the suffix saved by the previous invocation.
    cli.run([*args, "--output-format", "yml.xz", "--store-map", "--no-store-statistics"])
    report = yaml.safe_load(Path("results.yml").read_text())
    assert report["files"] == {"map": "trial.map.yml.xz"}
    assert Path("trial.map.yml.xz").is_file()
    with pytest.raises(ValueError, match="Select map output"):
        cli.par(["MUL_ESP", "--no-store-map", "--no-store-statistics"])


def test_legacy_output_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("ESP.yml").write_text("job: ESP\noutput_file: old.esp.json.gz\n")
    output = cli.par(["ESP"]).output
    assert output.path("default") == "old.esp.json.gz"
    assert cli.par(["ESP", "-o", "new.npz"]).output.path("default") == "new.npz"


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


def test_multipole_statistics_follow_mesh_weights(tmp_path, monkeypatch):
    from qcp_global_utils.environment.file_handling import dump_content_to_file, load_json_or_yaml
    from qcp_objects.config.units import Unit, conversion_factor
    from qcp_objects.objects.grids import TriangulatedSurface

    # A unit monopole gives potentials of 1, 1/2 and 1/4 hartree at these vertices.
    geometry = dict(vertices=[[1, 0, 0], [0, 2, 0], [0, 0, 4]], faces=[[0, 1, 2]], length_units="BOHR")
    moments = dict(atom_types=[1], atom_coordinates=[[0, 0, 0]], spherical_moments=[{"mon": [1.0]}])
    factor = conversion_factor(Unit.HARTREE, Unit.KJ_MOL)
    maps = []
    for rule, options, mean, rmsd in (
        ("triangle_surfaces", {}, 7/12, np.sqrt(7/72)),
        ("explicit", {"weights": [0, 1, 3]}, 5/16, np.sqrt(3)/16),
    ):
        # Change only the quadrature, running each job from its own compressed surface file.
        directory = tmp_path / rule
        directory.mkdir()
        monkeypatch.chdir(directory)
        mesh = TriangulatedSurface(**geometry, weight_type=rule, **options)
        dump_content_to_file(mesh.model_dump(), "mesh.json.xz")
        dump_content_to_file(moments, "moments.json")
        cli.run(["MUL_ESP", "--mom", "moments.json", "--grid", "mesh.json.xz", "-o", "map.json.xz", "--execute"])

        # Compare the worker's saved summary with the analytic weighted mean and RMS deviation.
        maps.append(load_json_or_yaml("map.json.xz"))
        report = load_json_or_yaml("results.yml")
        stats = load_json_or_yaml(report["files"]["statistics"])
        assert stats["mean"] / factor == pytest.approx(mean)
        assert stats["rmsd"] / factor == pytest.approx(rmsd)
        assert stats["rms"] / factor == pytest.approx(np.hypot(mean, rmsd))
        assert stats["p95_abs_abv"] / factor == pytest.approx(1 if rule == "triangle_surfaces" else 0.5)
        assert [stats["min"] / factor, stats["max"] / factor] == pytest.approx([0.25, 1.0])

    # The maximum occurs at the zero-weight vertex in the second run.
    assert maps[0]["weights_sha256"] != maps[1]["weights_sha256"]
    assert maps[0]["grid_points_sha256"] == maps[1]["grid_points_sha256"]
    assert maps[0]["triangles_sha256"] == maps[1]["triangles_sha256"]
    assert maps[0]["scalars"] == maps[1]["scalars"]
    np.testing.assert_allclose(np.asarray(maps[0]["scalars"]) / factor, [1, 0.5, 0.25])


@pytest.mark.parametrize("job", ["ISODENS_SURF", "ESP", "MUL_ESP", "KLD"])
def test_memory_limit_reaches_job_scope(job, monkeypatch, tmp_path):
    from qcp_global_utils.shell_processes import memory_scope

    # Drive the CLI parser and the actual dispatch path, intercepting only scope creation.
    monkeypatch.chdir(tmp_path)
    cli.run([job, "--memory-limit", "512M"])
    config = cli.load_controller(Path(f"{job}.yml"))
    calls = []
    monkeypatch.setattr(memory_scope, "run_in_memory_scope", lambda command, limit: calls.append(limit))
    cli.execute_job(config)
    assert calls == ["512M"]
