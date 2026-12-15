"""Service unit templates for running ``openvox daemon`` headless."""
from __future__ import annotations


def render_systemd_unit(config_path: str = "/etc/openvox/openvox.toml", *,
                        socket_path: str = "/run/openvox/openvox.sock",
                        user: str = "openvox") -> str:
    return (
        "[Unit]\n"
        "Description=OpenVox Offline Voice Engine Daemon\n"
        "After=sound.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"User={user}\n"
        "RuntimeDirectory=openvox\n"
        "RuntimeDirectoryMode=0750\n"
        f"ExecStart=/usr/bin/env openvox daemon --config {config_path} --socket {socket_path}\n"
        "Restart=on-failure\n"
        "RestartSec=2\n"
        "NoNewPrivileges=yes\n"
        "PrivateTmp=yes\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )


def render_windows_service_xml(config_path: str = "C:\\ProgramData\\OpenVox\\openvox.toml", *,
                               port: int = 8765) -> str:
    return (
        "<service>\n"
        "  <id>OpenVoxDaemon</id>\n"
        "  <name>OpenVox Voice Engine</name>\n"
        "  <description>Offline speech-to-text, TTS, and voice agent daemon.</description>\n"
        "  <executable>openvox</executable>\n"
        f"  <arguments>daemon --config \"{config_path}\" --host 127.0.0.1 --port {int(port)}</arguments>\n"
        "  <onfailure action=\"restart\" delay=\"3 sec\"/>\n"
        "</service>\n"
    )
