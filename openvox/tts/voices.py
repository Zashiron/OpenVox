import os

from openvox.tts.cloned_backend import ClonedVoiceBackend, CLONED_VOICE_ID
from openvox.tts.models import validate_voice

def is_profile_voice(voice) -> bool:
    if hasattr(voice, "conditionals"):
        return True
    if isinstance(voice, (str, os.PathLike)):
        return os.fspath(voice).endswith(".ovx")
    return False


def resolve_voice(voice, kokoro_backend, device: str, *, profile_manager=None):
    """Return (backend, voice_id): Kokoro for a built-in name, or a
    ClonedVoiceBackend for an .ovx profile path or managed profile id/name."""
    if is_profile_voice(voice):
        if isinstance(voice, (str, os.PathLike)) and not os.path.isfile(voice):
            raise FileNotFoundError(f"voice profile not found: {voice}")
        from openvox.core.devices import resolve_torch_device
        return ClonedVoiceBackend(voice, device=resolve_torch_device(device)), CLONED_VOICE_ID
    if isinstance(voice, str) and profile_manager is not None:
        managed_path = profile_manager.resolve(voice)
        if managed_path is not None:
            from openvox.core.devices import resolve_torch_device
            return ClonedVoiceBackend(managed_path, device=resolve_torch_device(device)), CLONED_VOICE_ID
    validate_voice(voice)
    return kokoro_backend, voice
