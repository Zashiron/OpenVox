# OpenVox for ROS 2

Two packages:

- `openvox_msgs`: `Transcript`, `WordTiming`, `AgentState`, `AudioBuffer` messages and the `Speak` action.
- `openvox_ros`: the `openvox_node` node and `openvox.launch.py`.

| Name | Kind | Type |
| --- | --- | --- |
| `/openvox/stt/partial`, `/openvox/stt/final` | topic | `openvox_msgs/Transcript` (text, timings, confidence, speaker) |
| `/openvox/tts/speak` | action | `openvox_msgs/Speak`: feedback is the playback state; cancelling stops speech |
| `/openvox/tts/stop` | service | `std_srvs/Trigger` |
| `/openvox/agent/state` | topic | `openvox_msgs/AgentState` |
| `/openvox/audio/in`, `/openvox/audio/out` | topic | `openvox_msgs/AudioBuffer` (with `ros_audio:=true`) |
| `/diagnostics` | topic | `diagnostic_msgs/DiagnosticArray` |

The node publishes what was said and how confident recognition was. It never turns speech into robot actions; that decision belongs to your own nodes.

## Build and run

```bash
pip install "openvox[stt,tts]"                     # into the Python ROS uses
cd ~/ros2_ws/src && ln -s /path/to/OpenVox/ros/openvox_msgs /path/to/OpenVox/ros/openvox_ros .
cd ~/ros2_ws && colcon build --packages-select openvox_msgs openvox_ros && source install/setup.bash
ros2 launch openvox_ros openvox.launch.py config_file:=/path/to/openvox.toml
ros2 action send_goal /openvox/tts/speak openvox_msgs/action/Speak "{text: 'Hello from the robot.'}" --feedback
```

`ros_audio:=true` takes the microphone from `/openvox/audio/in` and publishes speech on `/openvox/audio/out` instead of using the local sound devices.

Status: the node is tested in the OpenVox suite against a stand-in rclpy (`tests/integrations/test_ros_node.py`); it has not yet been built with colcon on a ROS 2 distribution.
