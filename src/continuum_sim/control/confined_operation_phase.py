"""Engine-independent phase control for confined-space operations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping


class ConfinedOperationPhase(str, Enum):
    """Task-level phases for staged confined-space operation."""

    INITIALIZE = "initialize"
    BASE_APPROACH = "base_approach"
    COOPERATIVE_INSERTION = "cooperative_insertion"
    BASE_LOCK = "base_lock"
    LOCAL_OPERATION = "local_operation"
    RETREAT = "retreat"
    COMPLETE = "complete"
    SAFETY_STOP = "safety_stop"


@dataclass(frozen=True)
class PhaseActivation:
    """Controllable subsystems enabled during one operation phase."""

    base_enabled: bool
    executor_enabled: bool
    observer_enabled: bool


DEFAULT_PHASE_ACTIVATIONS: Mapping[
    ConfinedOperationPhase, PhaseActivation
] = MappingProxyType(
    {
        ConfinedOperationPhase.INITIALIZE: PhaseActivation(False, False, False),
        ConfinedOperationPhase.BASE_APPROACH: PhaseActivation(True, False, False),
        ConfinedOperationPhase.COOPERATIVE_INSERTION: PhaseActivation(
            True, True, True
        ),
        ConfinedOperationPhase.BASE_LOCK: PhaseActivation(False, False, False),
        ConfinedOperationPhase.LOCAL_OPERATION: PhaseActivation(False, True, True),
        ConfinedOperationPhase.RETREAT: PhaseActivation(True, True, True),
        ConfinedOperationPhase.COMPLETE: PhaseActivation(False, False, False),
        ConfinedOperationPhase.SAFETY_STOP: PhaseActivation(False, False, False),
    }
)


_ALLOWED_TRANSITIONS: Mapping[
    ConfinedOperationPhase, frozenset[ConfinedOperationPhase]
] = MappingProxyType(
    {
        ConfinedOperationPhase.INITIALIZE: frozenset(
            {
                ConfinedOperationPhase.BASE_APPROACH,
                ConfinedOperationPhase.SAFETY_STOP,
            }
        ),
        ConfinedOperationPhase.BASE_APPROACH: frozenset(
            {
                ConfinedOperationPhase.COOPERATIVE_INSERTION,
                ConfinedOperationPhase.BASE_LOCK,
                ConfinedOperationPhase.SAFETY_STOP,
            }
        ),
        ConfinedOperationPhase.COOPERATIVE_INSERTION: frozenset(
            {
                ConfinedOperationPhase.BASE_LOCK,
                ConfinedOperationPhase.RETREAT,
                ConfinedOperationPhase.SAFETY_STOP,
            }
        ),
        ConfinedOperationPhase.BASE_LOCK: frozenset(
            {
                ConfinedOperationPhase.LOCAL_OPERATION,
                ConfinedOperationPhase.RETREAT,
                ConfinedOperationPhase.SAFETY_STOP,
            }
        ),
        ConfinedOperationPhase.LOCAL_OPERATION: frozenset(
            {
                ConfinedOperationPhase.RETREAT,
                ConfinedOperationPhase.COMPLETE,
                ConfinedOperationPhase.SAFETY_STOP,
            }
        ),
        ConfinedOperationPhase.RETREAT: frozenset(
            {
                ConfinedOperationPhase.COMPLETE,
                ConfinedOperationPhase.SAFETY_STOP,
            }
        ),
        ConfinedOperationPhase.COMPLETE: frozenset(),
        ConfinedOperationPhase.SAFETY_STOP: frozenset(),
    }
)


@dataclass(frozen=True)
class PhaseTransition:
    """Recorded result of one accepted phase transition."""

    previous_phase: ConfinedOperationPhase
    phase: ConfinedOperationPhase
    reason: str


class ConfinedOperationStateMachine:
    """Own phase progression and expose subsystem activation diagnostics.

    Transition conditions remain the responsibility of the task controller.
    This keeps the state machine independent of engine geometry, simulation
    backends, and task-specific waypoint policies.
    """

    def __init__(
        self,
        *,
        activation_overrides: Mapping[
            ConfinedOperationPhase, PhaseActivation
        ] | None = None,
    ) -> None:
        self._activations = dict(DEFAULT_PHASE_ACTIVATIONS)
        if activation_overrides is not None:
            self._activations.update(activation_overrides)
        self._phase = ConfinedOperationPhase.INITIALIZE
        self._phase_step = 0
        self._transition_reason = "initialized"

    @property
    def phase(self) -> ConfinedOperationPhase:
        return self._phase

    @property
    def phase_step(self) -> int:
        return self._phase_step

    @property
    def transition_reason(self) -> str:
        return self._transition_reason

    @property
    def activation(self) -> PhaseActivation:
        return self._activations[self._phase]

    @property
    def terminal(self) -> bool:
        return self._phase in (
            ConfinedOperationPhase.COMPLETE,
            ConfinedOperationPhase.SAFETY_STOP,
        )

    def advance_step(self) -> int:
        """Record one control cycle in the current phase."""

        self._phase_step += 1
        return self._phase_step

    def can_transition_to(self, phase: ConfinedOperationPhase) -> bool:
        """Return whether ``phase`` is a valid successor of the current phase."""

        return phase in _ALLOWED_TRANSITIONS[self._phase]

    def transition_to(
        self,
        phase: ConfinedOperationPhase,
        *,
        reason: str,
    ) -> PhaseTransition:
        """Enter an allowed successor and reset its phase-local step counter."""

        next_phase = ConfinedOperationPhase(phase)
        if not self.can_transition_to(next_phase):
            raise ValueError(
                f"Invalid confined-operation transition: "
                f"{self._phase.value} -> {next_phase.value}."
            )
        normalized_reason = str(reason).strip()
        if not normalized_reason:
            raise ValueError("A non-empty transition reason is required.")
        previous = self._phase
        self._phase = next_phase
        self._phase_step = 0
        self._transition_reason = normalized_reason
        return PhaseTransition(previous, next_phase, normalized_reason)

    def safety_stop(self, *, reason: str) -> PhaseTransition:
        """Enter the terminal safety state from any non-terminal phase."""

        if self.terminal:
            raise ValueError(
                f"Cannot safety-stop terminal phase {self._phase.value}."
            )
        previous = self._phase
        normalized_reason = str(reason).strip()
        if not normalized_reason:
            raise ValueError("A non-empty safety-stop reason is required.")
        self._phase = ConfinedOperationPhase.SAFETY_STOP
        self._phase_step = 0
        self._transition_reason = normalized_reason
        return PhaseTransition(previous, self._phase, normalized_reason)

    def diagnostics(self) -> dict[str, object]:
        """Return the common per-cycle phase record used by later demos."""

        activation = self.activation
        return {
            "phase": self._phase.value,
            "phase_step": self._phase_step,
            "transition_reason": self._transition_reason,
            "base_enabled": activation.base_enabled,
            "executor_enabled": activation.executor_enabled,
            "observer_enabled": activation.observer_enabled,
        }
