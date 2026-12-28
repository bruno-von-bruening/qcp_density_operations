from operator import attrgetter
from pathlib import Path
from typing import Annotated, ClassVar, Generic, Literal, TypeVar, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, WrapValidator, field_validator, model_validator
from qcp_global_utils.parser.parser import controller_model, is_placeholder
from qcp_global_utils.pydantic.pydantic import pdtc_file


def _allow_placeholder(value, validate_file):
    if isinstance(value, str) and is_placeholder(value):
        return value
    return validate_file(value)


InputFile = Annotated[pdtc_file, WrapValidator(_allow_placeholder)]
PositiveCount = Annotated[int, Field(strict=True, ge=1, le=2147483647)]


Engine = TypeVar("Engine", bound=str)


class EngineConfig(BaseModel, Generic[Engine]):
    """Engine selection and tile size shared by KLD, ESP and distributed multipoles."""

    model_config = ConfigDict(extra="forbid")
    engine: Engine = "fortran"
    tile_size: PositiveCount = 8192


# Preserve the original Python import name.
EngineExecution = EngineConfig


class HardwareSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    threads: PositiveCount | None = None
    memory_limit: str | None = None

    @field_validator("memory_limit", mode="before")
    @classmethod
    def normalize_limit(cls, value):
        if value is None:
            return None
        from qcp_global_utils.shell_processes.memory_scope import validate_memory_limit
        return validate_memory_limit(value)


DensityEngine = Literal["auto", "fortran", "gbasis"]


class DensityEvaluationSettings(EngineConfig[DensityEngine]):
    wave_function: InputFile | None = controller_model.make_placeholder("fchk_file")
    engine: DensityEngine = "auto"
    tile_size: PositiveCount | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_options(cls, options):
        if not isinstance(options, dict):
            return options
        options = dict(options)
        for old, new in (("backend", "engine"), ("batch_size", "tile_size")):
            if old in options:
                options.setdefault(new, options.pop(old))
        if options.get("engine") == "native":
            options["engine"] = "fortran"
        return options

    def evaluator_options(self, threads):
        backend = "native" if self.engine == "fortran" else self.engine
        return dict(backend=backend, batch_size=self.tile_size, max_threads=threads)


class MolecularDensitySettings(DensityEvaluationSettings):
    engine: DensityEngine = "fortran"
    tile_size: PositiveCount | None = 8192
    density_file: InputFile | None = None
    save_density: str | None = None

    @model_validator(mode="after")
    def check_density_files(self):
        if self.density_file and self.save_density:
            raise ValueError("Choose either density_file or save_density")
        return self


def _input_is_set(value):
    if isinstance(value, list):
        return bool(value) and all(_input_is_set(item) for item in value)
    return value is not None and not (isinstance(value, str) and is_placeholder(value))


class JobController(controller_model, validate_assignment=True):
    """Reusable settings for configured jobs."""

    _execute_once: bool = PrivateAttr(default=False)
    _write_config: bool = PrivateAttr(default=True)
    legacy_fields: ClassVar[dict[str, str]] = {}

    # Each group requires at least one of its listed input fields.
    required_inputs: ClassVar[tuple[tuple[str, ...], ...]] = ()

    hardware: HardwareSettings = HardwareSettings()
    execute: bool = Field(False, description="Execute the configured job when invoked by qcp_dens")

    def require_inputs(self) -> None:
        """Report all missing inputs before execution."""
        missing = []
        for alternatives in self.required_inputs:
            if not any(_input_is_set(attrgetter(path)(self)) for path in alternatives):
                missing.append(" or ".join(path.rsplit(".", 1)[-1] for path in alternatives))
        if missing:
            raise ValueError(f"Provide {', '.join(missing)} before executing {self.job}.")

    @property
    def file_path(self):
        return str(Path(self.directory) / (self.filename or f"{type(self).__name__}.yml"))

    def write(self, output_file=None):
        return super().write(output_file or f"{type(self).__name__}_example.yml")

    @staticmethod
    def _ordered_settings(settings):
        first = ("job", "job_targets", "job_execution", "density_evaluation")
        last = ("execute", "hardware")
        middle = [key for key in settings if key not in first and key not in last]
        return {key: settings[key] for key in (*first, *middle, *last) if key in settings}

    def model_dump(self, **kwargs):
        return self._ordered_settings(super().model_dump(**kwargs))

    @classmethod
    def example(cls, exclude=None, **kwargs):
        return cls._ordered_settings(super().example(exclude=exclude, **kwargs))

    @classmethod
    def write_example(cls, output_file=None):
        if output_file is None:
            output_file = f"{cls.__name__}_example.yml"
        with open(output_file, "w", encoding="utf-8") as stream:
            yaml.safe_dump(cls.example(), stream, sort_keys=False)
        return output_file

    @classmethod
    def normalize_settings(cls, settings):
        if not isinstance(settings, dict):
            return settings
        settings = dict(settings)
        if "output" in cls.model_fields:
            from .output import normalize_output
            normalize_output(settings)
        for old, path in cls.legacy_fields.items():
            source = settings
            if "." in old:
                parent, old = old.split(".")
                if not isinstance(settings.get(parent), dict):
                    continue
                source = settings[parent] = dict(settings[parent])
            if old in source:
                section, field = path.split(".")
                value = source.pop(old)
                current = dict(settings.get(section, {}))
                current.setdefault(field, value)
                settings[section] = current
        return settings

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_settings(cls, settings):
        return cls.normalize_settings(settings)

class density_eval_controller(JobController):
    required_inputs = (("density_evaluation.wave_function",),)
    density_evaluation: DensityEvaluationSettings = DensityEvaluationSettings()
    legacy_fields = {"wave_function": "density_evaluation.wave_function"}

    @classmethod
    def normalize_settings(cls, settings):
        settings = super().normalize_settings(settings)
        # Translate saved names before CLI overrides are merged with job defaults.
        if isinstance(settings, dict) and "density_evaluation" in settings:
            settings["density_evaluation"] = DensityEvaluationSettings.normalize_options(settings["density_evaluation"])
        return settings

    @property
    def source_file(self):
        path = self.density_evaluation.wave_function
        return None if path is None or is_placeholder(path) else path

    def require_wave_function(self):
        if self.source_file is None:
            raise ValueError("Provide density_evaluation.wave_function before executing this job.")
        return self.source_file


class MolecularDensityController(density_eval_controller):
    density_evaluation: MolecularDensitySettings = MolecularDensitySettings()


def add_common_arguments(parser, input_path, controller):
    execution = controller.model_fields.get("job_execution")
    has_engine = execution is not None and issubclass(execution.annotation, EngineConfig)
    if has_engine:
        engines = get_args(execution.annotation.model_fields["engine"].annotation)
        parser.add_argument("--engine", dest="job_execution.engine", choices=engines)
        parser.add_argument("--tile-size", dest="job_execution.tile_size", type=int)
    if issubclass(controller, density_eval_controller):
        parser.add_argument("--wfn", dest="density_evaluation.wave_function", type=input_path, metavar="<fchk_file>")
        engine_flags = ["--density-engine", "--backend"]
        tile_flags = ["--density-tile-size", "--batch-size"]
        if not has_engine:
            engine_flags.append("--engine")
            tile_flags.append("--tile-size")
        parser.add_argument(*engine_flags, dest="density_evaluation.engine", choices=(*get_args(DensityEngine), "native"))
        parser.add_argument(*tile_flags, dest="density_evaluation.tile_size", type=int)
    if issubclass(controller, MolecularDensityController):
        cache = parser.add_mutually_exclusive_group()
        cache.add_argument("--density-file", "--read-grid", dest="density_evaluation.density_file", type=input_path)
        cache.add_argument("--save-density", "--write-grid", dest="density_evaluation.save_density", type=input_path)
    parser.add_argument("--threads", dest="hardware.threads", type=int)
    parser.add_argument("--memory-limit", dest="hardware.memory_limit")
    from .output import add_output_arguments
    add_output_arguments(parser, controller)
