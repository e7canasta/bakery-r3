"""
PipelineManifest — Complete serializable pipeline topology.

Follows the Manifest/Descriptor pattern used by workflow engines:
- Airflow: DAG serialization → dag.serialize()
- Temporal: WorkflowDefinition → JSON-serializable workflow spec
- Kubernetes: Resource Spec → YAML/JSON manifest
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from bakery_runtime.manifest.descriptors import (
    DependencyDescriptor,
    FilterPolicyDescriptor,
    ModelManifest,
    ScheduleDescriptor,
    StageDescriptor,
    ValidationMode,
)

if TYPE_CHECKING:
    from bakery_runtime.filtering import FilterPolicy

MANIFEST_SCHEMA_VERSION = 3
SUPPORTED_MANIFEST_VERSIONS = (2, 3)


def _resolve_validation_mode(mode: ValidationMode | str) -> ValidationMode:
    if isinstance(mode, ValidationMode):
        return mode
    if isinstance(mode, str):
        try:
            return ValidationMode(mode)
        except ValueError as exc:
            allowed = ", ".join(v.value for v in ValidationMode)
            raise ValueError(
                f"Invalid validation mode {mode!r}. Allowed values: {allowed}."
            ) from exc
    raise TypeError(
        "PipelineManifest.from_dict: mode must be ValidationMode or str, "
        f"got {type(mode).__name__}"
    )


def _validate_manifest_version(
    data: Dict[str, Any], validation_mode: ValidationMode
) -> None:
    manifest_version = data.get("manifest_version")
    if validation_mode == ValidationMode.STRICT:
        if manifest_version is None:
            raise ValueError(
                "PipelineManifest.from_dict(..., mode='strict') requires "
                "'manifest_version' in payload."
            )
        if not isinstance(manifest_version, int):
            raise TypeError(
                "PipelineManifest.from_dict: 'manifest_version' must be an int "
                "in strict mode."
            )
        if manifest_version not in SUPPORTED_MANIFEST_VERSIONS:
            supported = ", ".join(str(v) for v in SUPPORTED_MANIFEST_VERSIONS)
            raise ValueError(
                f"Unsupported manifest_version {manifest_version}. "
                f"Supported versions: {supported}."
            )
    elif manifest_version is not None and not isinstance(manifest_version, int):
        raise TypeError(
            "PipelineManifest.from_dict: 'manifest_version' must be an int "
            "when present."
        )


def _parse_model_manifest(model_data: object, idx: int) -> ModelManifest:
    if not isinstance(model_data, dict):
        raise TypeError(
            f"PipelineManifest.from_dict: stage[{idx}].model must be a dict, "
            f"got {type(model_data).__name__}"
        )

    input_shape_raw = model_data.get("input_shape", ())
    if input_shape_raw is None:
        input_shape = ()
    else:
        input_shape = tuple(input_shape_raw)

    return ModelManifest(
        model_name=str(model_data.get("model_name", "")),
        model_type=str(model_data.get("model_type", "")),
        resolution=int(model_data.get("resolution", 0)),
        precision=str(model_data.get("precision", "")),
        device=str(model_data.get("device", "")),
        confidence=float(model_data.get("confidence", 0.0)),
        input_shape=input_shape,
        num_outputs=int(model_data.get("num_outputs", 0)),
        postprocessor=str(model_data.get("postprocessor", "")),
        model_path=str(model_data.get("model_path", "")),
    )


def _parse_schedule_descriptor(schedule_data: object, idx: int) -> ScheduleDescriptor:
    if not isinstance(schedule_data, dict):
        raise TypeError(
            f"PipelineManifest.from_dict: stage[{idx}].schedule must be a dict, "
            f"got {type(schedule_data).__name__}"
        )

    schedule_params_raw = schedule_data.get("params")
    if schedule_params_raw is None:
        schedule_params = {k: v for k, v in schedule_data.items() if k != "policy_type"}
    elif isinstance(schedule_params_raw, dict):
        schedule_params = dict(schedule_params_raw)
    else:
        raise TypeError(
            "PipelineManifest.from_dict: "
            f"stage[{idx}].schedule.params must be a dict, got {type(schedule_params_raw).__name__}"
        )

    return ScheduleDescriptor(
        policy_type=str(schedule_data.get("policy_type", "")),
        params=schedule_params,
    )


def _parse_stage_descriptor(stage_data: object, idx: int) -> StageDescriptor:
    if not isinstance(stage_data, dict):
        raise TypeError(
            f"PipelineManifest.from_dict: stage[{idx}] must be a dict, "
            f"got {type(stage_data).__name__}"
        )

    model = _parse_model_manifest(stage_data.get("model", {}) or {}, idx)
    schedule = _parse_schedule_descriptor(stage_data.get("schedule", {}) or {}, idx)
    dependencies = _parse_dependency_list(stage_data.get("dependencies", []), idx)
    return StageDescriptor(
        name=str(stage_data.get("name", "")),
        role=str(stage_data.get("role", "")),
        schedule=schedule,
        model=model,
        dependencies=dependencies,
    )


def _parse_stage_list(raw_stages: object) -> List[StageDescriptor]:
    if raw_stages is None:
        raw_stages = []
    if not isinstance(raw_stages, list):
        raise TypeError(
            "PipelineManifest.from_dict: 'stages' must be a list, "
            f"got {type(raw_stages).__name__}"
        )
    return [_parse_stage_descriptor(stage_data, idx) for idx, stage_data in enumerate(raw_stages)]


def _payload_has_dependencies(raw_stages: object) -> bool:
    if not isinstance(raw_stages, list):
        return False
    for stage in raw_stages:
        if not isinstance(stage, dict):
            continue
        dependencies = stage.get("dependencies")
        if isinstance(dependencies, list) and len(dependencies) > 0:
            return True
    return False


def _parse_dependency_list(raw_dependencies: object, idx: int) -> List[DependencyDescriptor]:
    if raw_dependencies is None:
        return []
    if not isinstance(raw_dependencies, list):
        raise TypeError(
            "PipelineManifest.from_dict: "
            f"stage[{idx}].dependencies must be a list, got {type(raw_dependencies).__name__}"
        )

    dependencies: List[DependencyDescriptor] = []
    for dep_idx, dependency_data in enumerate(raw_dependencies):
        if not isinstance(dependency_data, dict):
            raise TypeError(
                "PipelineManifest.from_dict: "
                f"stage[{idx}].dependencies[{dep_idx}] must be a dict, got {type(dependency_data).__name__}"
            )
        dependencies.append(
            DependencyDescriptor(
                upstream_stage=str(dependency_data.get("upstream_stage", "")),
                policy=str(dependency_data.get("policy", "")),
            )
        )
    return dependencies


def _parse_filter_policy_descriptor(
    filter_policy_data: object,
) -> Optional[FilterPolicyDescriptor]:
    if filter_policy_data is None:
        return None
    if not isinstance(filter_policy_data, dict):
        raise TypeError(
            "PipelineManifest.from_dict: 'filter_policy' must be a dict or None"
        )

    # Current format: {"policy_type": "...", "params": {...}}
    # Legacy format: flat FilterPolicy payload without envelope.
    if "policy_type" in filter_policy_data:
        policy_type = str(filter_policy_data.get("policy_type", ""))
        params_raw = filter_policy_data.get("params", {})
    else:
        policy_type = "FilterPolicy"
        params_raw = filter_policy_data

    if params_raw is None:
        params = {}
    elif isinstance(params_raw, dict):
        params = dict(params_raw)
    else:
        raise TypeError("PipelineManifest.from_dict: filter_policy.params must be a dict")

    return FilterPolicyDescriptor(policy_type=policy_type, params=params)


@dataclass(frozen=True)
class PipelineManifest:
    """
    Complete serializable description of an inference pipeline topology.

    This is the "shadow DOM" of the orchestrator — a data-only mirror
    of the live pipeline structure. It captures:

    - What stages exist, in what order
    - What model backs each stage
    - How each stage is scheduled
    - What filtering policy is active

    The manifest is the single source of truth for pipeline introspection.
    """

    pipeline_type: str                              # e.g. "NModelInference"
    stages: List[StageDescriptor]                   # Ordered stage topology
    filter_policy: Optional[FilterPolicyDescriptor] # Post-NMS filter config

    @property
    def stage_names(self) -> List[str]:
        """Ordered list of stage identifiers."""
        return [s.name for s in self.stages]

    @property
    def num_stages(self) -> int:
        return len(self.stages)

    def stage(self, name: str) -> Optional[StageDescriptor]:
        """Look up a stage by name. Returns None if not found."""
        for s in self.stages:
            if s.name == name:
                return s
        return None

    def to_dict(self) -> Dict[str, Any]:
        """
        Serialize the full manifest to a JSON/YAML-ready dictionary.

        This is the format you'd write to a pipeline definition file.
        """
        manifest_version = (
            3
            if any(len(stage.dependencies) > 0 for stage in self.stages)
            else 2
        )
        return {
            "manifest_version": manifest_version,
            "pipeline_type": self.pipeline_type,
            "stages": [
                {
                    "name": s.name,
                    "role": s.role,
                    "schedule": s.schedule.to_dict(),
                    "model": s.model.to_dict(),
                    "dependencies": [d.to_dict() for d in s.dependencies],
                }
                for s in self.stages
            ],
            "filter_policy": (
                self.filter_policy.to_dict() if self.filter_policy else None
            ),
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        mode: ValidationMode | str = ValidationMode.TOLERANT,
    ) -> PipelineManifest:
        """
        Deserialize PipelineManifest from a dict payload.

        Supports current descriptor envelopes (`policy_type + params`) and
        legacy flat descriptor payloads where params were top-level fields.
        """
        if not isinstance(data, dict):
            raise TypeError(
                f"PipelineManifest.from_dict expects a dict, got {type(data).__name__}"
            )
        validation_mode = _resolve_validation_mode(mode)
        if (
            validation_mode == ValidationMode.TOLERANT
            and data.get("manifest_version") is None
            and _payload_has_dependencies(data.get("stages", []))
        ):
            raise ValueError(
                "PipelineManifest.from_dict: payloads with stage dependencies must "
                "include manifest_version."
            )
        _validate_manifest_version(data, validation_mode)
        stages = _parse_stage_list(data.get("stages", []))
        filter_policy = _parse_filter_policy_descriptor(data.get("filter_policy"))

        return cls(
            pipeline_type=str(data.get("pipeline_type", "")),
            stages=stages,
            filter_policy=filter_policy,
        )

    def to_config_params(self) -> Dict[str, Any]:
        """
        Extract reconstruction-friendly configuration parameters.

        Returns a best-effort config map that can be used to recreate a
        similar pipeline (assuming model instances are available).
        """
        config: Dict[str, Any] = {
            "pipeline_type": self.pipeline_type,
            "stages": [],
        }

        for stage in self.stages:
            interval: Optional[int] = None
            try:
                policy = stage.schedule.to_schedule_policy()
                interval = int(getattr(policy, "interval", 1))
            except ValueError:
                interval = None

            stage_config: Dict[str, Any] = {
                "name": stage.name,
                "role": stage.role,
                "model_name": stage.model.model_name,
                "model_type": stage.model.model_type,
                "resolution": stage.model.resolution,
                "precision": stage.model.precision,
                "device": stage.model.device,
                "confidence": stage.model.confidence,
                "input_shape": stage.model.input_shape,
                "num_outputs": stage.model.num_outputs,
                "postprocessor": stage.model.postprocessor,
                "model_path": stage.model.model_path,
                "schedule_policy_type": stage.schedule.policy_type,
                "schedule_params": dict(stage.schedule.params),
                "interval": interval,
                "dependencies": [dep.to_dict() for dep in stage.dependencies],
            }
            config["stages"].append(stage_config)

        seg_stage = next(
            (s for s in config["stages"] if s["role"] == "segmentation"),
            None,
        )
        pose_stage = next((s for s in config["stages"] if s["role"] == "pose"), None)

        if seg_stage is not None:
            config["seg_model_name"] = seg_stage["model_name"]
            config["seg_interval"] = seg_stage["interval"]
        if pose_stage is not None:
            config["pose_model_name"] = pose_stage["model_name"]
            config["pose_interval"] = pose_stage["interval"]

        if self.filter_policy is None:
            config["filter_policy"] = None
        else:
            try:
                config["filter_policy"] = self.filter_policy.to_filter_policy()
            except ValueError:
                config["filter_policy"] = None
                config["filter_policy_raw"] = self.filter_policy.to_dict()

        return config

    def __rich__(self):
        """
        Rich console rendering — the manifest renders itself because
        it IS the data. This is presentation of a value object,
        not business logic leaking into rendering.
        """
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text
        from rich.console import Group

        # Stage topology table
        table = Table(
            box=None,
            padding=(0, 2),
            show_header=True,
            header_style="bold underline",
        )
        table.add_column("Stage", style="cyan bold")
        table.add_column("Role", style="magenta")
        table.add_column("Model", style="green")
        table.add_column("Schedule", style="blue")
        table.add_column("Device", style="yellow")

        for stage in self.stages:
            m = stage.model
            model_label = f"{m.model_name} @ {m.resolution}px ({m.precision})"
            table.add_row(
                stage.name,
                stage.role,
                model_label,
                stage.schedule.human_label,
                m.device,
            )

        # Filter policy line
        if self.filter_policy:
            fp = self.filter_policy
            params_str = ", ".join(f"{k}={v}" for k, v in fp.params.items())
            policy_line = Text.from_markup(
                f"Filter: [bold]{fp.policy_type}[/bold]({params_str})"
            )
        else:
            policy_line = Text.from_markup("Filter: [dim]None[/dim]")

        return Panel(
            Group(table, Text(""), policy_line),
            title=f"[bold magenta]{self.pipeline_type}[/bold magenta]",
            subtitle="[dim]Pipeline Manifest · Bakery Runtime[/dim]",
            border_style="magenta",
            expand=False,
        )
