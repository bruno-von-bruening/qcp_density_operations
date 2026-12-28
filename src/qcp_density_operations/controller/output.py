"""Output naming and optional ESP products shared by surface jobs."""

from argparse import BooleanOptionalAction

from pydantic import BaseModel, ConfigDict, model_validator
from qcp_global_utils.environment.file_handling import OutputFormat


class OutputSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True, validate_default=True)
    filename: str | None = None
    format: OutputFormat = OutputFormat.JSON_XZ

    def path(self, default):
        return str(OutputFormat(self.format).path(self.filename or default))


class ESPOutputSettings(OutputSettings):
    store_map: bool = True
    store_statistics: bool = True

    @model_validator(mode="after")
    def require_output(self):
        if not (self.store_map or self.store_statistics):
            raise ValueError("Select map output, statistics, or both")
        return self


def normalize_output(settings):
    # Infer the suffix within each layer before merging saved settings and CLI flags.
    if "output_file" in settings:
        if "output" in settings:
            raise ValueError("Use either output or the legacy output_file")
        settings["output"] = {"filename": settings.pop("output_file")}
    output = settings.get("output")
    if isinstance(output, dict) and output.get("filename"):
        stem, fmt = OutputFormat.split_path(output["filename"])
        if fmt is not None:
            output = settings["output"] = dict(output, filename=str(stem))
            output.setdefault("format", fmt.value)


def add_output_arguments(parser, controller):
    if "output" not in controller.model_fields:
        parser.add_argument("-o", "--output-file", dest="output_file")
        return

    # ESP jobs can write a map and statistics independently.
    parser.add_argument("-o", "--output-file", dest="output.filename")
    parser.add_argument("--output-format", dest="output.format", choices=[fmt.value for fmt in OutputFormat])
    if issubclass(controller.model_fields["output"].annotation, ESPOutputSettings):
        parser.add_argument("--store-map", dest="output.store_map", action=BooleanOptionalAction)
        parser.add_argument("--store-statistics", dest="output.store_statistics", action=BooleanOptionalAction)
