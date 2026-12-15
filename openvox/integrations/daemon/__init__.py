"""Headless OpenVox daemon and language-neutral IPC protocol."""
from openvox.integrations.daemon.protocol import (
    FRAME_AUDIO,
    FRAME_JSON,
    PROTOCOL_VERSION,
    decode_audio_frame,
    encode_audio_frame,
    encode_json_frame,
    read_frame,
    write_frame,
)
from openvox.integrations.daemon.server import OpenVoxDaemon
from openvox.integrations.daemon.client import DaemonClient
from openvox.integrations.daemon.services import render_systemd_unit, render_windows_service_xml

__all__ = [
    "PROTOCOL_VERSION",
    "FRAME_JSON",
    "FRAME_AUDIO",
    "encode_json_frame",
    "encode_audio_frame",
    "decode_audio_frame",
    "read_frame",
    "write_frame",
    "OpenVoxDaemon",
    "DaemonClient",
    "render_systemd_unit",
    "render_windows_service_xml",
]
