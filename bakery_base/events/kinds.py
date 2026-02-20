"""Unified event taxonomy for the semantic event mesh."""

from __future__ import annotations

from enum import StrEnum


class EventKind(StrEnum):
    """Canonical event kinds emitted by Luna and Sense."""

    # Luna workflow milestones
    PIPELINE_STARTED = "pipeline.started"
    PIPELINE_STOP_REQUESTED = "pipeline.stop.requested"
    PIPELINE_STOPPED = "pipeline.stopped"
    FRAME_ACCEPTED = "frame.accepted"
    SENSE_COMPLETED = "sense.completed"
    ENTITIES_BUILT = "entities.built"
    FRAME_EMITTED = "frame.emitted"

    # Sense state events
    SENSE_GOP_BOUNDARY = "sense.gop.boundary"
    SENSE_SCENE_STABILIZED = "sense.scene.stabilized"
    SENSE_SCENE_DESTABILIZED = "sense.scene.destabilized"
    SENSE_CAPABILITY_MET = "sense.capability.met"
    SENSE_CAPABILITY_VIOLATED = "sense.capability.violated"

    @classmethod
    def luna_kinds(cls) -> frozenset["EventKind"]:
        """Return all workflow milestone kinds."""
        return frozenset(
            {
                cls.PIPELINE_STARTED,
                cls.PIPELINE_STOP_REQUESTED,
                cls.PIPELINE_STOPPED,
                cls.FRAME_ACCEPTED,
                cls.SENSE_COMPLETED,
                cls.ENTITIES_BUILT,
                cls.FRAME_EMITTED,
            }
        )

    @classmethod
    def sense_kinds(cls) -> frozenset["EventKind"]:
        """Return all perception state event kinds."""
        return frozenset(
            {
                cls.SENSE_GOP_BOUNDARY,
                cls.SENSE_SCENE_STABILIZED,
                cls.SENSE_SCENE_DESTABILIZED,
                cls.SENSE_CAPABILITY_MET,
                cls.SENSE_CAPABILITY_VIOLATED,
            }
        )
