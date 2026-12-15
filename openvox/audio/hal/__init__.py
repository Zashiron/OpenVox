"""Audio hardware abstraction: device protocols, discovery and adapters."""
from openvox.audio.hal.devices import (CaptureDevice, PlaybackDevice, DeviceInfo,
                                       list_devices)
from openvox.audio.hal.adapters import (SoundDeviceCapture, SoundDevicePlayback,
                                        FileCapture, ArrayCapture, NullCapture,
                                        MemoryPlayback)

__all__ = ["CaptureDevice", "PlaybackDevice", "DeviceInfo", "list_devices",
           "SoundDeviceCapture", "SoundDevicePlayback", "FileCapture", "ArrayCapture",
           "NullCapture", "MemoryPlayback"]
