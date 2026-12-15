"""The OpenVox ROS 2 node (spec 12.4).

Interfaces:

| Name | Kind | Type |
| --- | --- | --- |
| /openvox/stt/partial, /openvox/stt/final | topic | openvox_msgs/Transcript |
| /openvox/tts/speak | action | openvox_msgs/Speak (feedback = state; cancel = stop speaking) |
| /openvox/tts/stop | service | std_srvs/Trigger |
| /openvox/agent/state | topic | openvox_msgs/AgentState |
| /openvox/audio/in, /openvox/audio/out | topic | openvox_msgs/AudioBuffer (ros_audio:=true) |
| /diagnostics | topic | diagnostic_msgs/DiagnosticArray |

All ROS-independent logic lives in ``openvox.integrations.ros2`` (tested in
the core suite); this module only translates to and from ROS types. The node
publishes transcripts with their confidence; it never maps speech to robot
actions.
"""
from __future__ import annotations

import threading

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus  # noqa: F401  (ensures action_msgs is present)
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from openvox_msgs.action import Speak
from openvox_msgs.msg import AgentState, AudioBuffer, Transcript, WordTiming
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger

from openvox.integrations.ros2 import messages as ov
from openvox.integrations.ros2.bridge import (
    TOPICS,
    OpenVoxROSBridge,
    ROSAudioCaptureAdapter,
    ROSAudioPlaybackAdapter,
)


class OpenVoxNode(Node):
    def __init__(self, *, runtime_factory=None) -> None:
        super().__init__("openvox")
        self.declare_parameter("config_file", "")
        self.declare_parameter("listen", True)
        self.declare_parameter("ros_audio", False)
        self.declare_parameter("diagnostics_period_s", 1.0)
        config_file = self.get_parameter("config_file").value or None
        listen = bool(self.get_parameter("listen").value)
        ros_audio = bool(self.get_parameter("ros_audio").value)
        period = float(self.get_parameter("diagnostics_period_s").value)

        group = ReentrantCallbackGroup()
        self._pubs = {
            TOPICS["stt_partial"]: self.create_publisher(Transcript, TOPICS["stt_partial"], 10),
            TOPICS["stt_final"]: self.create_publisher(Transcript, TOPICS["stt_final"], 10),
            TOPICS["agent_state"]: self.create_publisher(AgentState, TOPICS["agent_state"], 10),
            TOPICS["diagnostics"]: self.create_publisher(DiagnosticArray, TOPICS["diagnostics"], 10),
        }

        kwargs = {}
        self._capture = None
        if ros_audio:
            out = self.create_publisher(AudioBuffer, TOPICS["audio_out"], 50)
            self._capture = ROSAudioCaptureAdapter()
            self.create_subscription(AudioBuffer, TOPICS["audio_in"], self._on_audio_in, 50,
                                     callback_group=group)
            kwargs["capture_device"] = self._capture
            kwargs["playback_factory"] = lambda: ROSAudioPlaybackAdapter(
                lambda audio, sr: out.publish(self._audio_msg(audio, sr)))
        if runtime_factory is None:
            from openvox.core.runtime import Runtime

            def runtime_factory(**kw):
                return Runtime.from_config(config_file, **kw)
        self.runtime = runtime_factory(**kwargs)
        self.bridge = OpenVoxROSBridge(self.runtime, publish_fn=self._publish).start()

        self._speak = ActionServer(
            self, Speak, TOPICS["tts_speak"], execute_callback=self._execute_speak,
            goal_callback=lambda goal: GoalResponse.ACCEPT,
            cancel_callback=lambda goal_handle: CancelResponse.ACCEPT,
            callback_group=group)
        self.create_service(Trigger, TOPICS["tts_stop"], self._on_stop, callback_group=group)
        self.create_timer(period, self.bridge.build_diagnostics, callback_group=group)

        self._stt_cancel = None
        self._stt_thread = None
        if listen:
            self._start_listening()

    # ------------------------------------------------------------ STT loop

    def _start_listening(self) -> None:
        from openvox.core.cancel import CancelToken
        self._stt_cancel = CancelToken()
        stt = self.runtime.stt()

        def loop():
            try:
                for _ in stt.stream(cancel=self._stt_cancel):   # events reach the bridge
                    pass
            except Exception as exc:
                self.get_logger().error(f"speech recognition stopped: {type(exc).__name__}: {exc}")
        self._stt_thread = threading.Thread(target=loop, daemon=True, name="openvox-ros-stt")
        self._stt_thread.start()

    # ---------------------------------------------------------- callbacks

    def _execute_speak(self, goal_handle):
        g = goal_handle.request
        goal = ov.SpeakGoal(text=g.text, voice=g.voice, speed=float(g.speed) or 1.0)

        def feedback(fb: ov.SpeakFeedback) -> None:
            msg = Speak.Feedback()
            msg.state = fb.state
            msg.spoken_text = fb.spoken_text
            goal_handle.publish_feedback(msg)

        res = self.bridge.handle_speak_action(
            goal, on_feedback=feedback, cancel_check=lambda: goal_handle.is_cancel_requested)
        if res.cancelled or goal_handle.is_cancel_requested:
            goal_handle.canceled()
        elif res.completed:
            goal_handle.succeed()
        else:
            goal_handle.abort()
        out = Speak.Result()
        out.completed = res.completed
        out.cancelled = res.cancelled
        out.spoken_text = res.spoken_text
        out.error = res.error
        return out

    def _on_stop(self, request, response):
        response.success, response.message = self.bridge.handle_tts_stop()
        return response

    def _on_audio_in(self, msg) -> None:
        if msg.encoding == "int16":
            samples = np.frombuffer(bytes(msg.data), np.int16).astype(np.float32) / 32768.0
        else:                                   # "float32"
            samples = np.frombuffer(bytes(msg.data), np.float32)
        if msg.channels > 1:
            samples = samples.reshape(-1, msg.channels).mean(axis=1)
        self._capture.push(samples, int(msg.sample_rate))

    # ----------------------------------------------------------- outbound

    def _audio_msg(self, audio, sample_rate: int):
        msg = AudioBuffer()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.sample_rate = int(sample_rate)
        msg.channels = 1
        msg.encoding = "float32"
        msg.data = np.ascontiguousarray(audio, dtype=np.float32).tobytes()
        return msg

    def _publish(self, topic: str, payload) -> None:
        pub = self._pubs.get(topic)
        if pub is None:
            return
        if isinstance(payload, ov.TranscriptMsg):
            msg = Transcript()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.utterance_id = payload.utterance_id
            msg.text = payload.text
            msg.is_partial = payload.is_partial
            msg.start, msg.end = float(payload.start), float(payload.end)
            msg.language = payload.language
            msg.avg_logprob = float(payload.avg_logprob)
            msg.no_speech_prob = float(payload.no_speech_prob)
            msg.speaker = payload.speaker
            words = []
            for w in payload.words:
                wt = WordTiming()
                wt.word, wt.start, wt.end, wt.probability = w.word, w.start, w.end, w.probability
                words.append(wt)
            msg.words = words
        elif isinstance(payload, ov.DiagnosticStatusMsg):
            status = DiagnosticStatus()
            status.level = bytes([payload.level])
            status.name = payload.name
            status.message = payload.message
            status.hardware_id = "openvox"
            status.values = [KeyValue(key=k, value=v) for k, v in payload.values.items()]
            msg = DiagnosticArray()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.status = [status]
        elif isinstance(payload, dict) and topic == TOPICS["agent_state"]:
            msg = AgentState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.old_state = str(payload.get("old", ""))
            msg.new_state = str(payload.get("new", ""))
            msg.reason = str(payload.get("reason") or "")
        else:
            return
        pub.publish(msg)

    def destroy_node(self):
        if self._stt_cancel is not None:
            self._stt_cancel.cancel("node shutting down")
        self.bridge.stop()
        if self._stt_thread is not None:
            self._stt_thread.join(timeout=5.0)
        self.runtime.stop()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = OpenVoxNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
