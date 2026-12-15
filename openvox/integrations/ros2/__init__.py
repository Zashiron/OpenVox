"""Decoupled ROS 2 bridge for OpenVox (works with rclpy or duck-typed mock nodes)."""
from openvox.integrations.ros2.messages import (
    MSG_DEFINITIONS,
    AudioBufferMsg,
    DiagnosticStatusMsg,
    SpeakFeedback,
    SpeakGoal,
    SpeakResult,
    TranscriptMsg,
    WordTimingMsg,
)
from openvox.integrations.ros2.bridge import (
    TOPICS,
    OpenVoxROSBridge,
    ROSAudioCaptureAdapter,
    ROSAudioPlaybackAdapter,
)

__all__ = [
    "MSG_DEFINITIONS",
    "WordTimingMsg",
    "TranscriptMsg",
    "SpeakGoal",
    "SpeakFeedback",
    "SpeakResult",
    "AudioBufferMsg",
    "DiagnosticStatusMsg",
    "TOPICS",
    "OpenVoxROSBridge",
    "ROSAudioCaptureAdapter",
    "ROSAudioPlaybackAdapter",
]
