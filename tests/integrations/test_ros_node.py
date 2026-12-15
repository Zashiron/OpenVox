"""The ROS 2 package (ros/openvox_msgs, ros/openvox_ros).

rclpy needs a ROS 2 installation, so the node runs here against a stand-in
rclpy that records what the node registers and publishes. That checks the
node's wiring and type conversions; building with colcon and running on a
ROS 2 distribution (Humble/Jazzy) is still required on Linux."""
import os
import sys
import time
import types
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROS = os.path.join(os.path.dirname(__file__), "..", "..", "ros")


class _Msg:
    """Any ROS message: attributes default to empty; nested header.stamp."""

    def __init__(self, **kw):
        self.header = types.SimpleNamespace(stamp=None)
        self.__dict__.update(kw)


def _msg_type(name):
    return type(name, (_Msg,), {})


class _Pub:
    def __init__(self, topic):
        self.topic, self.sent = topic, []

    def publish(self, msg):
        self.sent.append(msg)


class _Node:
    preset: dict = {}           # parameters as if given on the command line

    def __init__(self, name):
        self.name, self.pubs, self.subs, self.services, self.timers = name, {}, {}, {}, []
        self.params = dict(type(self).preset)

    def declare_parameter(self, name, default):
        self.params.setdefault(name, default)

    def get_parameter(self, name):
        return types.SimpleNamespace(value=self.params[name])

    def create_publisher(self, typ, topic, qos):
        self.pubs[topic] = _Pub(topic)
        return self.pubs[topic]

    def create_subscription(self, typ, topic, cb, qos, **kw):
        self.subs[topic] = cb

    def create_service(self, typ, name, cb, **kw):
        self.services[name] = cb

    def create_timer(self, period, cb, **kw):
        self.timers.append(cb)

    def get_clock(self):
        return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: "stamp"))

    def get_logger(self):
        return types.SimpleNamespace(error=print, info=print)

    def destroy_node(self):
        return True


class _ActionServer:
    servers = []

    def __init__(self, node, typ, name, execute_callback, **kw):
        self.name, self.execute = name, execute_callback
        _ActionServer.servers.append(self)


class _GoalHandle:
    def __init__(self, request, cancel_after=None):
        self.request, self.feedback, self.outcome = request, [], None
        self._cancel_after, self._t0 = cancel_after, time.monotonic()

    @property
    def is_cancel_requested(self):
        return self._cancel_after is not None and time.monotonic() - self._t0 > self._cancel_after

    def publish_feedback(self, m):
        self.feedback.append(m)

    def succeed(self):
        self.outcome = "succeeded"

    def canceled(self):
        self.outcome = "canceled"

    def abort(self):
        self.outcome = "aborted"


@pytest.fixture
def ros_node(monkeypatch):
    mods = {
        "rclpy": types.ModuleType("rclpy"),
        "rclpy.node": types.SimpleNamespace(Node=_Node),
        "rclpy.action": types.SimpleNamespace(ActionServer=_ActionServer,
                                              CancelResponse=types.SimpleNamespace(ACCEPT=1),
                                              GoalResponse=types.SimpleNamespace(ACCEPT=1)),
        "rclpy.callback_groups": types.SimpleNamespace(ReentrantCallbackGroup=lambda: None),
        "rclpy.executors": types.SimpleNamespace(MultiThreadedExecutor=object),
        "action_msgs": types.ModuleType("action_msgs"),
        "action_msgs.msg": types.SimpleNamespace(GoalStatus=_msg_type("GoalStatus")),
        "diagnostic_msgs": types.ModuleType("diagnostic_msgs"),
        "diagnostic_msgs.msg": types.SimpleNamespace(
            DiagnosticArray=_msg_type("DiagnosticArray"), DiagnosticStatus=_msg_type("DiagnosticStatus"),
            KeyValue=_msg_type("KeyValue")),
        "openvox_msgs": types.ModuleType("openvox_msgs"),
        "openvox_msgs.msg": types.SimpleNamespace(
            AgentState=_msg_type("AgentState"), AudioBuffer=_msg_type("AudioBuffer"),
            Transcript=_msg_type("Transcript"), WordTiming=_msg_type("WordTiming")),
        "openvox_msgs.action": types.SimpleNamespace(Speak=types.SimpleNamespace(
            Feedback=_msg_type("Feedback"), Result=_msg_type("Result"), Goal=_msg_type("Goal"))),
        "std_srvs": types.ModuleType("std_srvs"),
        "std_srvs.srv": types.SimpleNamespace(Trigger=object),
    }
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.syspath_prepend(os.path.join(ROS, "openvox_ros"))
    sys.modules.pop("openvox_ros.node", None)
    from openvox_ros import node as node_mod
    yield node_mod
    sys.modules.pop("openvox_ros.node", None)


def _tts_backend():
    from openvox.tts.backend import TTSResult

    class Tone:
        sample_rate = 24000

        def synthesize(self, text, voice, speed):
            return TTSResult(audio=np.full(4800, 0.1, np.float32), sample_rate=24000)

        def stream_segments(self, segments, voice, speed):
            for _ in segments:
                time.sleep(0.05)
                yield self.synthesize("", voice, speed)

        def voices(self):
            return ["af_heart"]
    return Tone()


def _runtime_factory(**kw):
    from openvox.audio.hal.adapters import MemoryPlayback, NullCapture
    from openvox.core.config import load_config
    from openvox.core.runtime import Runtime
    from openvox.tts import TTSEngine
    kw.setdefault("capture_device", NullCapture())
    kw.setdefault("playback_factory", MemoryPlayback)
    rt = Runtime(load_config(env={}, overrides={"audio": {"aec": "none"}}), **kw)
    rt.tts = lambda **k: TTSEngine(backend=_tts_backend(), runtime=rt, **k)
    return rt


def test_node_publishes_transcripts_agent_state_and_diagnostics(ros_node):
    from openvox.core.events import AgentStateChanged, STTFinal, STTPartial
    _ActionServer.servers.clear()
    _Node.preset = {"listen": False}
    n = ros_node.OpenVoxNode(runtime_factory=_runtime_factory)
    try:
        rt = n.runtime
        rt.events.publish(STTPartial(text="hel", committed="", volatile="hel", utterance_id="u1",
                                     t_audio_end=0.2))
        rt.events.publish(STTFinal(text="hello", start=0.0, end=0.5, utterance_id="u1", language="en",
                                   avg_logprob=-0.2, no_speech_prob=0.01))
        rt.events.publish(AgentStateChanged(old="listening", new="thinking", reason=""))
        rt.events.flush(2.0)
        final = n.pubs["/openvox/stt/final"].sent[-1]
        assert final.text == "hello" and final.is_partial is False and final.language == "en"
        assert abs(final.avg_logprob + 0.2) < 1e-6 and final.header.stamp == "stamp"
        assert n.pubs["/openvox/stt/partial"].sent[-1].is_partial is True
        st = n.pubs["/openvox/agent/state"].sent[-1]
        assert (st.old_state, st.new_state) == ("listening", "thinking")
        for timer in n.timers:
            timer()
        diag = n.pubs["/diagnostics"].sent[-1].status[0]
        assert diag.level == b"\x00" and diag.name == "openvox_runtime"
        assert {kv.key for kv in diag.values} >= {"state", "policy"}
        assert [s.name for s in _ActionServer.servers] == ["/openvox/tts/speak"]
        assert "/openvox/tts/stop" in n.services
    finally:
        n.destroy_node()


def test_speak_action_succeeds_streams_feedback_and_cancels(ros_node):
    _ActionServer.servers.clear()
    _Node.preset = {"listen": False}
    n = ros_node.OpenVoxNode(runtime_factory=_runtime_factory)
    try:
        execute = _ActionServer.servers[-1].execute
        gh = _GoalHandle(types.SimpleNamespace(text="One. Two. Three.", voice="", speed=0.0))
        res = execute(gh)
        assert gh.outcome == "succeeded" and res.completed is True and res.cancelled is False
        assert gh.feedback and gh.feedback[0].state == "playing"
        gh = _GoalHandle(types.SimpleNamespace(text=" ".join(["Sentence."] * 40), voice="", speed=1.0),
                         cancel_after=0.1)
        res = execute(gh)
        assert gh.outcome == "canceled" and res.cancelled is True
        resp = n.services["/openvox/tts/stop"](None, types.SimpleNamespace(success=None, message=None))
        assert resp.success is True
    finally:
        n.destroy_node()


def test_ros_audio_in_feeds_the_runtime_microphone(ros_node):
    _Node.preset = {"listen": False, "ros_audio": True}
    n = ros_node.OpenVoxNode(runtime_factory=_runtime_factory)
    try:
        assert "/openvox/audio/in" in n.subs and "/openvox/audio/out" in n.pubs
        reader = n.runtime.capture_bus().reader("test", sample_rate=16000)   # like STT does
        pcm = (np.ones(3200) * 16384).astype(np.int16).tobytes()
        n.subs["/openvox/audio/in"](types.SimpleNamespace(encoding="int16", channels=1,
                                                         sample_rate=16000, data=pcm))
        frame = reader.read(timeout=5)
        assert frame is not None and abs(float(frame.samples.mean()) - 0.5) < 1e-3
        reader.close()
        out = n._audio_msg(np.zeros(240, np.float32), 24000)
        assert out.encoding == "float32" and len(out.data) == 960 and out.sample_rate == 24000
    finally:
        n.destroy_node()


def test_ros_interface_files_match_the_python_definitions():
    from openvox.integrations.ros2.messages import MSG_DEFINITIONS
    root = os.path.join(ROS, "openvox_msgs")
    cmake = open(os.path.join(root, "CMakeLists.txt"), encoding="utf-8").read()
    for rel, body in MSG_DEFINITIONS.items():
        assert open(os.path.join(root, rel), encoding="utf-8").read() == body, rel
        assert f'"{rel}"' in cmake, rel
    for pkg in ("openvox_msgs", "openvox_ros"):
        tree = ET.parse(os.path.join(ROS, pkg, "package.xml"))
        assert tree.getroot().findtext("name") == pkg
    deps = {e.text for e in ET.parse(os.path.join(ROS, "openvox_ros", "package.xml")).getroot()
            if e.tag == "exec_depend"}
    assert {"rclpy", "openvox_msgs", "std_srvs", "diagnostic_msgs"} <= deps
    launch = open(os.path.join(ROS, "openvox_ros", "launch", "openvox.launch.py"), encoding="utf-8").read()
    compile(launch, "openvox.launch.py", "exec")
    assert 'executable="openvox_node"' in launch
