"""Module 4: Autonomous Agent, Planner, Action Registry, Verification, and Recovery."""

from agent.action_executor import (
    ActionExecutionOutcome,
    ActionExecutor,
    ConfirmationCallback,
    SafetyConfirmationRequest,
)
from agent.action_registry import (
    ActionName,
    ActionRegistry,
    PlannedAction,
    SafetyAssessment,
)
from agent.agent import AgentEvent, AgentRunResult, AutonomousAgent, detect_login_form
from agent.agent_memory import (
    AgentMemory,
    CompletedStepRecord,
    FailedAttemptRecord,
    ObservationSnapshot,
)
from agent.planner import AgentPlanner, PlannerError
from agent.recovery import RecoveryDecision, RecoveryManager
from agent.verification import ActionVerifier, VerificationResult

__all__ = [
    "ActionExecutionOutcome",
    "ActionExecutor",
    "ActionName",
    "ActionRegistry",
    "ActionVerifier",
    "AgentEvent",
    "AgentMemory",
    "AgentPlanner",
    "AgentRunResult",
    "AutonomousAgent",
    "CompletedStepRecord",
    "ConfirmationCallback",
    "FailedAttemptRecord",
    "ObservationSnapshot",
    "PlannedAction",
    "PlannerError",
    "RecoveryDecision",
    "RecoveryManager",
    "SafetyAssessment",
    "SafetyConfirmationRequest",
    "VerificationResult",
    "detect_login_form",
]
