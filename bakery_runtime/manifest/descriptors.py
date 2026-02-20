"""
Manifest descriptors — serializable representations of pipeline components.

These are the "manifest DTOs" that describe the pipeline topology without
binding to live instances.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from bakery_runtime.scheduling.policies import ConditionalSchedule, SchedulePolicy
    from bakery_runtime.filtering import FilterPolicy


class ValidationMode(StrEnum):
    TOLERANT = "tolerant"
    STRICT = "strict"


@dataclass(frozen=True)
class ScheduleDescriptor:
    """
    Describes a scheduling policy without binding to its implementation.

    This is the manifest representation of a SchedulePolicy.
    The live policy object stays in the orchestrator — the manifest carries
    only the declarative description.
    """

    policy_type: str          # e.g. "FixedInterval", "AlwaysRun"
    params: Dict[str, Any]    # e.g. {"interval": 5}

    @classmethod
    def from_policy(cls, policy: object) -> ScheduleDescriptor:
        """Extract descriptor from a live SchedulePolicy instance."""
        policy_type = type(policy).__name__

        # Preferred path: policy-owned serialization contract.
        params: Dict[str, Any] = {}
        manifest_params = getattr(policy, "manifest_params", None)
        if callable(manifest_params):
            params = manifest_params()

        return cls(policy_type=policy_type, params=params)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_type": self.policy_type,
            "params": self.params,
        }

    def to_schedule_policy(self) -> "SchedulePolicy | ConditionalSchedule":
        """
        Rebuild a built-in schedule policy from this descriptor.

        Supported policy types:
        - FixedInterval
        - AlwaysRun
        - TimeBasedSchedule
        """
        from bakery_runtime.scheduling.policies import (
            AlwaysRun,
            FixedInterval,
            TimeBasedSchedule,
        )

        if self.policy_type == "FixedInterval":
            interval_raw = self.params.get("interval", 5)
            try:
                interval = int(interval_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid FixedInterval interval: {interval_raw!r}"
                ) from exc
            return FixedInterval(interval=interval)

        if self.policy_type == "AlwaysRun":
            return AlwaysRun()

        if self.policy_type == "TimeBasedSchedule":
            value_raw = self.params.get("min_interval_ms", 0.0)
            try:
                min_interval_ms = float(value_raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid TimeBasedSchedule min_interval_ms: {value_raw!r}"
                ) from exc
            return TimeBasedSchedule(min_interval_ms=min_interval_ms)

        raise ValueError(
            f"SchedulePolicy '{self.policy_type}' is not restorable. "
            "Only FixedInterval, AlwaysRun, and TimeBasedSchedule are supported."
        )

    @property
    def human_label(self) -> str:
        """Human-readable schedule description."""
        if self.policy_type == "FixedInterval":
            interval = self.params.get("interval", "?")
            if interval == 1:
                return "Cada frame"
            return f"Cada {interval} frames"
        if self.policy_type == "AlwaysRun":
            return "Cada frame"
        if self.policy_type == "TimeBasedSchedule":
            min_interval_ms = self.params.get("min_interval_ms", "?")
            return f"Cada {min_interval_ms} ms"
        return self.policy_type


@dataclass(frozen=True)
class StageDescriptor:
    """
    Describes one inference stage in the pipeline topology.

    This is the manifest representation of a ScheduledStage + its underlying model.
    Contains everything needed to understand, serialize, or recreate the stage.
    """

    name: str                    # Stage identifier (e.g. "seg", "pose")
    role: str                    # Semantic role (e.g. "segmentation", "pose")
    schedule: ScheduleDescriptor # How often this stage runs
    model: "ModelManifest"       # What model backs this stage
    dependencies: List["DependencyDescriptor"] = field(default_factory=list)


@dataclass(frozen=True)
class DependencyDescriptor:
    """Serializable dependency entry for one stage."""

    upstream_stage: str
    policy: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "upstream_stage": self.upstream_stage,
            "policy": self.policy,
        }


@dataclass(frozen=True)
class ModelManifest:
    """
    Serializable descriptor of a model instance.

    Describes the model's static configuration and runtime state (device, precision).
    Can be rendered to console (Rich) or serialized to JSON/YAML.
    """

    model_name: str              # e.g. "yolo11n-seg"
    model_type: str              # e.g. "segmentation", "pose"
    resolution: int              # e.g. 320
    precision: str               # e.g. "fp16"
    device: str                  # e.g. "GPU", "CPU"
    confidence: float            # e.g. 0.25
    input_shape: tuple           # e.g. (320, 320)
    num_outputs: int             # e.g. 2
    postprocessor: str           # e.g. "SegmentationPostprocessor"
    model_path: str = ""         # Optional — full path to model artifact

    @classmethod
    def from_model_instance(cls, instance: object) -> ModelManifest:
        """
        Extract manifest from a live ModelInstance (or ProcessingBackend).

        Uses get_summary() if available (ModelInstance contract),
        falls back to individual attribute probing for custom backends.
        """
        if hasattr(instance, "get_summary"):
            s = instance.get_summary()
            return cls(
                model_name=s.get("model_name", "unknown"),
                model_type=s.get("model_type", "unknown"),
                resolution=s.get("resolution", 0),
                precision=s.get("precision", "unknown"),
                device=s.get("active_device", "unknown"),
                confidence=s.get("confidence", 0.0),
                input_shape=tuple(s.get("input_shape", ())),
                num_outputs=s.get("num_outputs", 0),
                postprocessor=s.get("postprocessor", "unknown"),
                model_path=s.get("model_path", ""),
            )

        # Fallback for custom ProcessingBackend implementations
        input_shape = ()
        if hasattr(instance, "get_input_shape"):
            input_shape = instance.get_input_shape()

        return cls(
            model_name=getattr(instance, "model_name", "unknown"),
            model_type=getattr(instance, "model_type", "unknown"),
            resolution=getattr(instance, "resolution", 0),
            precision=getattr(instance, "precision", "unknown"),
            device=getattr(instance, "active_device", "unknown"),
            confidence=getattr(instance, "confidence", 0.0),
            input_shape=tuple(input_shape),
            num_outputs=0,
            postprocessor=type(instance).__name__,
        )

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "resolution": self.resolution,
            "precision": self.precision,
            "device": self.device,
            "confidence": self.confidence,
            "input_shape": list(self.input_shape),
            "num_outputs": self.num_outputs,
            "postprocessor": self.postprocessor,
        }
        if self.model_path:
            d["model_path"] = self.model_path
        return d

    def __rich__(self):
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        # Detail table
        table = Table(box=None, padding=(0, 2), show_header=False)
        table.add_column("Key", style="cyan bold")
        table.add_column("Value", style="yellow")

        table.add_row("Type", self.model_type)
        table.add_row("Resolution", f"{self.resolution}px")
        table.add_row("Precision", self.precision)
        table.add_row("Device", self.device)
        table.add_row("Confidence", f"{self.confidence:.2f}")
        table.add_row("Input Shape", str(self.input_shape))

        if self.model_path:
            # Truncate path if too long
            path_str = self.model_path
            if len(path_str) > 60:
                path_str = "..." + path_str[-57:]
            table.add_row("Path", Text(path_str, style="dim"))

        return Panel(
            table,
            title=f"[bold green]{self.model_name}[/bold green]",
            subtitle=f"[dim]{self.postprocessor}[/dim]",
            border_style="green",
            expand=False,
        )


@dataclass(frozen=True)
class FilterPolicyDescriptor:
    """
    Describes a filter policy without binding to the live instance.
    """

    policy_type: str
    params: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_policy(cls, policy: object) -> Optional[FilterPolicyDescriptor]:
        """Extract descriptor from a live FilterPolicy, or None if no policy."""
        if policy is None:
            return None

        params: Dict[str, Any] = {}
        to_dict = getattr(policy, "to_dict", None)
        if callable(to_dict):
            params = to_dict()

        return cls(
            policy_type=type(policy).__name__,
            params=params,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_type": self.policy_type,
            "params": self.params,
        }

    def to_filter_policy(self) -> "FilterPolicy":
        """
        Rebuild FilterPolicy from descriptor params.

        Raises:
            ValueError: If policy type is not FilterPolicy or params are invalid.
        """
        from bakery_runtime.filtering import FilterPolicy

        if self.policy_type != "FilterPolicy":
            raise ValueError(
                f"Cannot restore FilterPolicy from policy_type='{self.policy_type}'"
            )
        if not isinstance(self.params, dict):
            raise ValueError(
                f"FilterPolicy descriptor params must be a dict, got {type(self.params).__name__}"
            )

        try:
            return FilterPolicy.from_dict(self.params)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid FilterPolicy params: {exc}") from exc
