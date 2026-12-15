"""OpenVox — all-in-one offline voice engine.

``openvox.Runtime`` is the 2.x entry point (shared devices, unified config,
events); the per-engine classes (``openvox.stt.STTEngine`` ...) keep working
on their own. Importing ``openvox`` stays light: nothing heavy loads until an
engine is built.
"""
__version__ = "2.1.0"
__all__ = ["Runtime", "load_config", "OpenVoxConfig", "__version__"]


def __getattr__(name):
    if name == "Runtime":
        from openvox.core.runtime import Runtime
        return Runtime
    if name in ("load_config", "OpenVoxConfig"):
        from openvox.core import config
        return getattr(config, name)
    raise AttributeError(f"module 'openvox' has no attribute {name!r}")
