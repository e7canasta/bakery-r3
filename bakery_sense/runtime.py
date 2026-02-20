"""SenseRuntime wrapper over bakery-runtime NModelInference."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import threading
from typing import TYPE_CHECKING, Any

import numpy as np

from bakery_sense.context import StreamState
from bakery_sense.envelope import PerceptionEnvelope
from bakery_sense.events import SenseEventEmitter
from bakery_sense.manifest import RuntimeParams, SenseManifest, StageRole, StageSpec

if TYPE_CHECKING:
    from bakery_lens import Lens
    from bakery_runtime import ModelInstance
    from bakery_runtime.core.nmodel_inference import NModelInference
    from bakery_runtime.core.interceptors import StageInterceptor
    from bakery_runtime.filtering import FilterPolicy


@dataclass
class SenseHealth:
    """Aggregate health status for SenseRuntime.

    Note: Each SenseRuntime instance handles exactly one stream.
    For multi-stream scenarios, create multiple SenseRuntime instances.
    """

    is_ready: bool
    total_frames_processed: int
    avg_latency_ms: float
    cache_hit_rate: float
    errors: list[str] = field(default_factory=list)

    @property
    def active_cameras(self) -> int:
        """DEPRECATED: Always returns 1. Each SenseRuntime handles one stream."""
        import warnings

        warnings.warn(
            "SenseHealth.active_cameras is deprecated (always 1). "
            "Each SenseRuntime instance handles exactly one stream.",
            DeprecationWarning,
            stacklevel=2,
        )
        return 1


class SenseRuntime:
    """Perception runtime for a single video stream.

    Each SenseRuntime instance is responsible for one stream. For multi-stream
    scenarios, create multiple SenseRuntime instances sharing an OpenVINOPool.

    Example:
        # Single stream
        sense = SenseRuntime(runtime, manifest, stream_id="cam-001")
        envelope = sense.sense(frame, frame_id=0)

        # Multi-stream with shared pool
        pool = OpenVINOPool(device="GPU")
        pool.preload_from_catalog(repo, "yolo26n-seg", 640, n_slots=4)

        sense_cam1 = SenseRuntime(runtime1, manifest, stream_id="cam-001")
        sense_cam2 = SenseRuntime(runtime2, manifest, stream_id="cam-002")
    """

    def __init__(
        self,
        runtime: "NModelInference",
        manifest: SenseManifest,
        *,
        stream_id: str = "default",
        params: RuntimeParams | None = None,
        event_emitter: SenseEventEmitter | None = None,
    ) -> None:
        self._runtime = runtime
        self._manifest = manifest
        self._stream_id = stream_id
        self._params = params or RuntimeParams()
        self._event_emitter = event_emitter or SenseEventEmitter()

        # Single stream state (no dict lookup)
        self._state = StreamState(stream_id=stream_id)
        self._latency_capability_met: bool | None = None

        # Lock for aggregate metrics only
        self._lock = threading.Lock()

        self._total_frames = 0
        self._total_latency_ms = 0.0
        self._total_cache_hits = 0
        self._total_stage_samples = 0

    @classmethod
    def from_dual_models(
        cls,
        seg_instance: "ModelInstance",
        pose_instance: "ModelInstance",
        *,
        stream_id: str = "default",
        seg_interval: int = 5,
        pose_interval: int = 1,
        filter_policy: "FilterPolicy | None" = None,
        lens: "Lens | None" = None,
        gop_size: int = 1000,
        event_emitter: SenseEventEmitter | None = None,
    ) -> "SenseRuntime":
        """Create a SenseRuntime from seg/pose ModelInstance objects.

        This is a convenience factory for the common dual-model pipeline pattern.
        For scenarios with shared pool, prefer constructing NModelInference
        externally and passing it to the constructor.

        Args:
            seg_instance: Segmentation model instance
            pose_instance: Pose estimation model instance
            stream_id: Identifier for this stream (e.g., "cam-001", "rtsp-feed-1")
            seg_interval: Run segmentation every N frames
            pose_interval: Run pose every N frames
            filter_policy: Optional filtering policy
            lens: Optional lens for adaptive cropping
            gop_size: Frames between forced full inference
            event_emitter: Optional event emitter for diagnostics

        Returns:
            Configured SenseRuntime instance
        """
        from bakery_runtime.core.dependencies import DependencyPolicy, StageDependency
        from bakery_runtime.core.nmodel_inference import NModelInference
        from bakery_runtime.core.scheduled_model import ScheduledModel
        from bakery_runtime.core.scheduling import AlwaysRun, FixedInterval
        from bakery_runtime.core.stages import ScheduledStage
        from bakery_sense.interceptors import SenseLensStageInterceptor

        pose_schedule = AlwaysRun() if pose_interval <= 1 else FixedInterval(pose_interval)

        stages: tuple[ScheduledStage, ...] = (
            ScheduledStage(
                name="seg",
                role="segmentation",
                model=ScheduledModel(seg_instance, FixedInterval(seg_interval)),
            ),
            ScheduledStage(
                name="pose",
                role="pose",
                model=ScheduledModel(pose_instance, pose_schedule),
                dependencies=(
                    StageDependency("seg", DependencyPolicy.ACCEPT_CACHED),
                ),
            ),
        )

        manifest = SenseManifest.simple(
            manifest_id=f"dual-model-{stream_id}",
            stages=(
                StageSpec(
                    name="seg",
                    role=StageRole.SEGMENTATION,
                    model_path=str(seg_instance.info.model_path),
                    input_shape=seg_instance.get_input_shape(),
                    default_interval=seg_interval,
                ),
                StageSpec(
                    name="pose",
                    role=StageRole.POSE,
                    model_path=str(pose_instance.info.model_path),
                    input_shape=pose_instance.get_input_shape(),
                    default_interval=pose_interval,
                    dependencies=("seg",),
                ),
            ),
        )

        # Build NModelInference directly and inject it into SenseRuntime.
        runtime = NModelInference(stages=stages, filter_policy=filter_policy)

        interceptors: list[StageInterceptor] = []
        if lens is not None:
            interceptors.append(SenseLensStageInterceptor(lens))
        for interceptor in interceptors:
            runtime.add_interceptor(interceptor)

        return cls(
            runtime=runtime,
            manifest=manifest,
            stream_id=stream_id,
            params=RuntimeParams(gop_size=gop_size),
            event_emitter=event_emitter,
        )

    def sense(
        self,
        frame: np.ndarray,
        frame_id: int,
        *,
        timestamp: datetime | None = None,
        hints: dict[str, Any] | None = None,
    ) -> PerceptionEnvelope:
        """Process a single frame. Stream context is known at construction.

        Args:
            frame: Input frame (HxWx3, BGR format)
            frame_id: Sequential frame identifier
            timestamp: Optional timestamp for the frame. If not provided,
                uses datetime.now() after inference completes.
            hints: Optional hints dict for this frame (e.g., force_segmentation).
                Currently reserved for future use.

        Returns:
            PerceptionEnvelope with inference results and metadata
        """
        # hints reserved for future use (e.g., force_segmentation, confidence_override)
        _ = hints
        # GOP check (direct state access, no dict lookup)
        force_full = self._state.should_force_full(self._params.gop_size)
        if force_full:
            self._event_emitter.emit_gop_boundary(
                stream_id=self._stream_id,
                frame_id=frame_id,
                gop_size=self._params.gop_size,
                frames_since_full=self._state.frames_since_full,
            )
            self._runtime.reset()

        runtime_envelope = self._runtime.process_envelope(frame, frame_id)
        any_fresh = runtime_envelope.stages_executed > 0
        previous_stability = self._state.scene_stability
        observed_stability = 0.0 if any_fresh else 1.0
        self._state.update_stability(observed_stability)
        self._emit_stability_transition(
            frame_id=frame_id,
            previous_stability=previous_stability,
            current_stability=self._state.scene_stability,
        )
        self._emit_latency_capability_transition(
            frame_id=frame_id,
            latency_ms=runtime_envelope.total_latency_ms,
        )

        with self._lock:
            self._state.record_frame(frame_id, was_full=any_fresh)
            self._total_frames += 1
            self._total_latency_ms += runtime_envelope.total_latency_ms
            self._total_cache_hits += runtime_envelope.stages_cached
            self._total_stage_samples += (
                runtime_envelope.stages_executed + runtime_envelope.stages_cached
            )

        return PerceptionEnvelope.from_runtime_envelope(
            runtime_envelope=runtime_envelope,
            stream_id=self._stream_id,
            frame_id=frame_id,
            manifest=self._manifest,
            scene_stability=self._state.scene_stability,
            timestamp=timestamp,
        )

    @property
    def stream_id(self) -> str:
        """Return the stream identifier for this runtime."""
        return self._stream_id

    @property
    def params(self) -> RuntimeParams:
        return self._params

    def update_params(self, params: RuntimeParams) -> None:
        with self._lock:
            self._params = params

    @property
    def manifest(self) -> SenseManifest:
        return self._manifest

    def add_interceptor(self, interceptor: "StageInterceptor") -> None:
        self._runtime.add_interceptor(interceptor)

    def remove_interceptor(self, name: str) -> bool:
        return self._runtime.remove_interceptor(name)

    @property
    def interceptors(self) -> list["StageInterceptor"]:
        return self._runtime.interceptors

    def get_health(self) -> SenseHealth:
        runtime_health = self._runtime.get_health()

        with self._lock:
            avg_latency = (
                self._total_latency_ms / self._total_frames
                if self._total_frames > 0
                else 0.0
            )
            cache_hit_rate = (
                self._total_cache_hits / self._total_stage_samples
                if self._total_stage_samples > 0
                else 0.0
            )
            return SenseHealth(
                is_ready=runtime_health.is_ready,
                total_frames_processed=self._total_frames,
                avg_latency_ms=avg_latency,
                cache_hit_rate=cache_hit_rate,
                errors=runtime_health.validation_errors,
            )

    @property
    def is_ready(self) -> bool:
        return self._runtime.is_ready()

    def reset(self) -> None:
        """Reset all state and metrics."""
        with self._lock:
            self._state.clear_cache()
            self._latency_capability_met = None
            self._total_frames = 0
            self._total_latency_ms = 0.0
            self._total_cache_hits = 0
            self._total_stage_samples = 0

        self._runtime.reset()

    def shutdown(self) -> None:
        self.reset()

    def _emit_stability_transition(
        self,
        *,
        frame_id: int,
        previous_stability: float,
        current_stability: float,
    ) -> None:
        threshold = float(self._params.scene_stability_threshold)
        was_stable = previous_stability >= threshold
        is_stable = current_stability >= threshold
        if is_stable and not was_stable:
            self._event_emitter.emit_scene_stabilized(
                stream_id=self._stream_id,
                frame_id=frame_id,
                stability_score=current_stability,
                threshold=threshold,
            )
        elif was_stable and not is_stable:
            self._event_emitter.emit_scene_destabilized(
                stream_id=self._stream_id,
                frame_id=frame_id,
                stability_score=current_stability,
                threshold=threshold,
            )

    def _emit_latency_capability_transition(
        self,
        *,
        frame_id: int,
        latency_ms: float,
    ) -> None:
        capability = "latency.max_ms"
        threshold = float(self._manifest.max_latency_ms)
        is_met = latency_ms <= threshold

        previous = self._latency_capability_met
        if previous is None or previous != is_met:
            if is_met:
                self._event_emitter.emit_capability_met(
                    stream_id=self._stream_id,
                    frame_id=frame_id,
                    capability=capability,
                    metric=float(latency_ms),
                    threshold=threshold,
                )
            else:
                self._event_emitter.emit_capability_violated(
                    stream_id=self._stream_id,
                    frame_id=frame_id,
                    capability=capability,
                    metric=float(latency_ms),
                    threshold=threshold,
                )

        self._latency_capability_met = is_met
