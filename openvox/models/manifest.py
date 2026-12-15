"""Versioned model manifest schema and built-in OpenVox model catalog."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from openvox.core.errors import ModelError


@dataclass(frozen=True)
class ModelFile:
    path: str
    size: int = 0
    sha256: str = ""
    url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"path": self.path, "size": int(self.size), "sha256": self.sha256}
        if self.url is not None:
            d["url"] = self.url
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelFile":
        if not isinstance(raw, dict) or not raw.get("path"):
            raise ModelError("model file entry requires a non-empty 'path'")
        path = str(raw["path"])
        if os_unsafe_path(path):
            raise ModelError(f"unsafe model file path: {path!r}")
        return cls(
            path=path,
            size=int(raw.get("size", 0)),
            sha256=str(raw.get("sha256", "")).lower(),
            url=raw.get("url"),
        )


def os_unsafe_path(p: str) -> bool:
    norm = p.replace("\\", "/")
    return norm.startswith("/") or ".." in norm.split("/") or (len(norm) >= 2 and norm[1] == ":")


@dataclass(frozen=True)
class ModelManifest:
    model_id: str
    version: str
    task: str
    backend: str
    files: tuple[ModelFile, ...] = ()
    manifest_version: int = 1
    architecture: str = ""
    source: dict[str, Any] = field(default_factory=dict)
    license: str = ""
    languages: tuple[str, ...] = ()
    sample_rate: int = 16000
    devices: tuple[str, ...] = ("cpu", "cuda")
    precision: tuple[str, ...] = ("float32",)
    estimated_mb: int = 256
    requires: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.model_id or "/" in self.model_id or "\\" in self.model_id or ".." in self.model_id:
            raise ModelError(f"invalid model_id: {self.model_id!r}")
        if not self.version or "/" in self.version or "\\" in self.version or ".." in self.version:
            raise ModelError(f"invalid model version: {self.version!r}")
        if self.manifest_version != 1:
            raise ModelError(f"unsupported manifest_version: {self.manifest_version!r}")
        if self.sample_rate <= 0:
            raise ModelError(f"invalid sample_rate: {self.sample_rate!r}")
        if self.estimated_mb < 0:
            raise ModelError(f"invalid estimated_mb: {self.estimated_mb!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "model_id": self.model_id,
            "version": self.version,
            "task": self.task,
            "backend": self.backend,
            "architecture": self.architecture,
            "files": [f.to_dict() for f in self.files],
            "source": dict(self.source),
            "license": self.license,
            "languages": list(self.languages),
            "sample_rate": self.sample_rate,
            "devices": list(self.devices),
            "precision": list(self.precision),
            "estimated_mb": self.estimated_mb,
            "requires": dict(self.requires),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ModelManifest":
        if not isinstance(raw, dict):
            raise ModelError("manifest must be a JSON object")
        files = tuple(ModelFile.from_dict(f) for f in raw.get("files", ()))
        m = cls(
            manifest_version=int(raw.get("manifest_version", 1)),
            model_id=str(raw.get("model_id", "")),
            version=str(raw.get("version", "")),
            task=str(raw.get("task", "")),
            backend=str(raw.get("backend", "")),
            architecture=str(raw.get("architecture", "")),
            files=files,
            source=dict(raw.get("source") or {}),
            license=str(raw.get("license", "")),
            languages=tuple(raw.get("languages") or ()),
            sample_rate=int(raw.get("sample_rate", 16000)),
            devices=tuple(raw.get("devices") or ("cpu",)),
            precision=tuple(raw.get("precision") or ("float32",)),
            estimated_mb=int(raw.get("estimated_mb", 256)),
            requires=dict(raw.get("requires") or {}),
        )
        m.validate()
        return m


def _whisper(alias: str, repo_id: str, mb: int) -> ModelManifest:
    return ModelManifest(
        model_id=f"openvox.stt.whisper.{alias}",
        version="1.0",
        task="speech_to_text",
        backend="faster_whisper",
        architecture="whisper",
        source={"repo_id": repo_id},
        license="MIT",
        languages=("en",) if alias == "distil-large-v3" else ("multilingual",),
        sample_rate=16000,
        devices=("cpu", "cuda"),
        precision=("int8", "int8_float16", "int8_float32", "float16", "float32"),
        estimated_mb=mb,
        requires={"python": ["faster-whisper>=1.0.0"]},
    )


BUILTIN_MANIFESTS: dict[str, ModelManifest] = {
    "openvox.tts.kokoro.v1_0": ModelManifest(
        model_id="openvox.tts.kokoro.v1_0",
        version="1.0",
        task="text_to_speech",
        backend="kokoro_onnx",
        architecture="kokoro",
        files=(
            ModelFile(
                path="kokoro-v1.0.onnx",
                url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
            ),
            ModelFile(
                path="voices-v1.0.bin",
                url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
            ),
        ),
        source={"url": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"},
        license="Apache-2.0",
        languages=("en-us", "en-gb", "es", "fr-fr", "hi", "it", "ja", "pt-br", "cmn"),
        sample_rate=24000,
        devices=("cpu", "cuda"),
        precision=("float32",),
        estimated_mb=400,
        requires={"python": ["kokoro-onnx>=0.5.0"]},
    ),
    "openvox.stt.whisper.tiny": _whisper("tiny", "Systran/faster-whisper-tiny", 150),
    "openvox.stt.whisper.base": _whisper("base", "Systran/faster-whisper-base", 250),
    "openvox.stt.whisper.small": _whisper("small", "Systran/faster-whisper-small", 550),
    "openvox.stt.whisper.distil-large-v3": _whisper("distil-large-v3", "Systran/faster-distil-whisper-large-v3", 1600),
    "openvox.stt.whisper.large-v3": _whisper("large-v3", "Systran/faster-whisper-large-v3", 3100),
    "openvox.vad.silero.v5": ModelManifest(
        model_id="openvox.vad.silero.v5",
        version="5.0",
        task="vad",
        backend="silero_vad",
        architecture="silero",
        license="MIT",
        languages=("universal",),
        sample_rate=16000,
        devices=("cpu",),
        precision=("float32",),
        estimated_mb=16,
        requires={"python": ["pysilero-vad>=2.0.0"]},
    ),
    "openvox.clone.chatterbox.v1": ModelManifest(
        model_id="openvox.clone.chatterbox.v1",
        version="1.0",
        task="voice_cloning",
        backend="chatterbox",
        architecture="chatterbox",
        source={"repo_id": "ResembleAI/chatterbox"},
        files=tuple(ModelFile(path=p) for p in ("ve.safetensors", "t3_cfg.safetensors",
                                               "s3gen.safetensors", "tokenizer.json", "conds.pt")),
        license="MIT",
        languages=("en",),
        sample_rate=24000,
        devices=("cpu", "cuda"),
        precision=("float32", "float16"),
        estimated_mb=2400,
        requires={"python": ["chatterbox-tts>=0.1"]},
    ),
    "openvox.enhance.resemble.v1": ModelManifest(
        model_id="openvox.enhance.resemble.v1",
        version="1.0",
        task="speech_enhancement",
        backend="resemble_enhance",
        architecture="resemble_enhance",
        source={"repo_id": "ResembleAI/resemble-enhance", "subdir": "enhancer_stage2"},
        files=tuple(ModelFile(path=p) for p in ("hparams.yaml", "ds/G/latest",
                                               "ds/G/default/mp_rank_00_model_states.pt")),
        license="MIT",
        languages=("universal",),
        sample_rate=44100,
        devices=("cpu", "cuda"),
        precision=("float32",),
        estimated_mb=900,
        requires={"python": ["resemble-enhance"]},
    ),
    "openvox.aec.dtln.v1": ModelManifest(
        model_id="openvox.aec.dtln.v1",
        version="1.0",
        task="echo_cancellation",
        backend="dtln_aec",
        architecture="dtln",
        source={"repo_id": "breizhn/DTLN-aec"},
        files=tuple(ModelFile(path=f"dtln_aec_{n}_{k}.tflite")
                    for n in (128, 256, 512) for k in (1, 2)) + (ModelFile(path="LICENSE"),),
        license="MIT",
        languages=("universal",),
        sample_rate=16000,
        devices=("cpu",),
        precision=("float32",),
        estimated_mb=64,
        requires={"python": ["ai-edge-litert"]},
    ),
}


def get_builtin_manifest(model_id: str) -> ModelManifest | None:
    return BUILTIN_MANIFESTS.get(model_id)


def list_builtin_manifests() -> list[ModelManifest]:
    return [BUILTIN_MANIFESTS[k] for k in sorted(BUILTIN_MANIFESTS)]
