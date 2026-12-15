"""OpenVox core: runtime, configuration, events, errors (all import-light)."""
from openvox.core.cancel import CancelToken
from openvox.core.config import OpenVoxConfig, load_config
from openvox.core.errors import (
    AudioDeviceError,
    BackendError,
    CancelledError,
    ConfigError,
    LifecycleError,
    ModelError,
    ModelIntegrityError,
    ModelNotProvisioned,
    OpenVoxError,
    PolicyError,
    ProfileFormatError,
)

__all__ = [
    "OpenVoxError", "ConfigError", "PolicyError", "ModelError",
    "ModelNotProvisioned", "ModelIntegrityError", "AudioDeviceError",
    "BackendError", "ProfileFormatError", "LifecycleError", "CancelledError",
    "CancelToken", "OpenVoxConfig", "load_config", "Runtime",
]


def __getattr__(name):
    if name == "Runtime":
        from openvox.core.runtime import Runtime
        return Runtime
    raise AttributeError(name)
