"""One exception hierarchy for OpenVox.

Every error carries a stable ``code`` string so IPC clients can branch on it
without parsing messages. Classes also inherit the builtin type older code
raised (``ValueError``/``RuntimeError``) so existing ``except`` clauses keep
working.
"""


class OpenVoxError(Exception):
    code = "openvox_error"


class ConfigError(OpenVoxError, ValueError):
    code = "config_error"


class PolicyError(OpenVoxError, RuntimeError):
    """An action the active runtime policy forbids (e.g. a download in sovereign mode)."""
    code = "policy_error"


class ModelError(OpenVoxError, RuntimeError):
    code = "model_error"


class ModelNotProvisioned(ModelError):
    code = "model_not_provisioned"


class ModelIntegrityError(ModelError):
    code = "model_integrity_error"


class AudioDeviceError(OpenVoxError, RuntimeError):
    code = "audio_device_error"


class BackendError(OpenVoxError, RuntimeError):
    code = "backend_error"


class ProfileFormatError(OpenVoxError, ValueError):
    """The file is not a valid, intact OpenVox voice profile."""
    code = "profile_format_error"


class LifecycleError(OpenVoxError, RuntimeError):
    code = "lifecycle_error"


class CancelledError(OpenVoxError, RuntimeError):
    code = "cancelled"
