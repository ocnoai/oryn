"""Dependency-free admission for the signed, bundled MLX-Audio model families."""

from __future__ import annotations

from pathlib import PurePosixPath

from oryn_engine.model_metadata import validate_model_config
from oryn_engine.runtime_routing import canonical_digest

PACK_ID = "oryn.mlx-audio"
RUNNER_ID = "mlx-audio.shared-tasks"
QWEN3_TTS_CODEC_CONFIG = "speech_tokenizer/config.json"
ACE_MUSIC_ARCHITECTURE = "ace_music"
ACE_MUSIC_MODEL = "ace-music-v1-flash"
ACE_MUSIC_TASK = "text-to-audio"
ACE_MUSIC_MAX_LYRICS = 2_000
# Configs are hashed as canonical JSON so hub formatting does not affect admission.
# These are the active BF16 components reviewed at 5d871e92f030e22ff9f2f8b1c61c78ffc7de6549.
ACE_MUSIC_COMPONENT_DIGESTS = {
    "lm/config.json": "8801fc686ed5de9d752be0dfc6d6b4f0bfc15d6326d70a6d18b9ab36c590134d",
    "lm/loop/config.json": "e377cc9ab3ed285f5b5806ecfa7fbd031117f7ece20b38f0b6378e9932a79ee2",
    "lm/tokenizer_config.json": "8225759f7a1fd019b459c5f8b428fb343a39018e2d276b475785fe61192a572f",
    "dit/config.json": "774030c42826d0104c652f0490ab91849e759139c3fd8cb59adfcad4587e68d5",
    "dit/tokenizer/tokenizer_config.json": (
        "d1163c829311b997744618679cdc068f385a050cef0fbc8b8058d6b956653b02"
    ),
    "decoder/config.json": "3212c1259538020d65563e7c652573981700709a3c3b661199e239b17aedd022",
}
ACE_MUSIC_COMPONENT_CONFIGS = tuple(ACE_MUSIC_COMPONENT_DIGESTS)
ACE_MUSIC_LFS_FILES = {
    "lm/model.safetensors": (
        3_896_914_424,
        "f0349b60748138c2fb4cfade8c14ef9bfb6cb42336664b50470fef64fd213f88",
    ),
    "lm/loop/weights.safetensors": (
        8_397_032,
        "c89242cc2f040dc5c845f7c200cc2eb699a5158362968727b1d09ee0beb42c75",
    ),
    "lm/tokenizer.json": (
        26_084_173,
        "180dc437638af067d84fa6fc44cc14a0073785b6451684dd2a0c25115b4814e9",
    ),
    "dit/weights.safetensors": (
        5_875_962_576,
        "338b34787ac0dd4b35310de62f6025bd0a1fd4a33e89daf0aa602cc2f1252db9",
    ),
    "dit/tokenizer/tokenizer.json": (
        12_807_982,
        "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    ),
    "decoder/weights.safetensors": (
        724_341_928,
        "e36eb8810b8eb80ab82de01996c911a3633eeb4b7ddb0c54c7ca469219790d77",
    ),
}
ACE_MUSIC_FILES = tuple(sorted(("config.json", *ACE_MUSIC_COMPONENT_CONFIGS, *ACE_MUSIC_LFS_FILES)))
ACE_MUSIC_ESTIMATED_MEMORY = 24 * 1024**3
TASK_CONTRACTS = {
    "text-to-speech": "speech-synthesis-v1",
    "automatic-speech-recognition": "transcription-v1",
    ACE_MUSIC_TASK: "text-to-music-v1",
}
SAFE_SUFFIXES = {
    ".json",
    ".safetensors",
    ".txt",
    ".model",
    ".spm",
    ".tiktoken",
    ".jinja",
    ".npy",
    ".npz",
}


def architecture(config: dict) -> str | None:
    if config.get("model") == ACE_MUSIC_MODEL:
        return ACE_MUSIC_ARCHITECTURE
    value = config.get("model_type") or config.get("architecture")
    return value if isinstance(value, str) else None


def capability(config: dict, task: str | None) -> dict | None:
    from oryn_engine.generated_capabilities import generated_artifact

    if not isinstance(config, dict):
        return None
    model_type = architecture(config)
    if model_type is None:
        return None
    table = generated_artifact()["buildInputs"].get("mlxAudio", {}).get("models", {})
    if task is None:
        matches = [entries[model_type] for entries in table.values() if model_type in entries]
        return matches[0] if len(matches) == 1 else None
    return table.get(task, {}).get(model_type)


def effective_task(config: dict, task: str | None) -> str | None:
    if task is not None:
        return task
    entry = capability(config, None)
    return {
        "tts": "text-to-speech",
        "stt": "automatic-speech-recognition",
        "music": ACE_MUSIC_TASK,
    }.get(entry["category"] if entry else None)


def model_family(config: dict, task: str | None) -> str | None:
    entry = capability(config, task)
    return entry["family"] if entry else None


def validate_config(config: dict, task: str | None) -> dict:
    validate_model_config(config)
    entry = capability(config, task)
    if entry is None:
        raise ValueError("MLX-Audio model architecture or task is unavailable.")
    if config.get("auto_map") or config.get("custom_pipelines") or config.get("trust_remote_code"):
        raise ValueError("MLX-Audio repository code is unavailable.")
    if entry["family"] == ACE_MUSIC_ARCHITECTURE:
        components = config.get("components")
        if (
            config.get("model") != ACE_MUSIC_MODEL
            or set(config) != {"model", "components", "code"}
            or not isinstance(config["code"], str)
            or not isinstance(components, dict)
            or components.get("lm")
            != {
                "role": "language model",
                "precision": "bf16",
                "loop_depths": [1, 2, 3],
                "default_loop_depth": 2,
            }
            or components.get("dit") != {"role": "dit"}
            or components.get("decoder") != {"role": "audio decoder"}
        ):
            raise ValueError("ACE Music Flash component roles do not match the reviewed layout.")
    return config


def validate_ace_music_components(configs: dict[str, dict]) -> None:
    if configs.keys() != ACE_MUSIC_COMPONENT_DIGESTS.keys():
        raise ValueError("ACE Music Flash component configuration is incomplete.")
    for name, config in configs.items():
        validate_model_config(config)
        if canonical_digest(config) != ACE_MUSIC_COMPONENT_DIGESTS[name]:
            raise ValueError(f"Unreviewed ACE Music Flash component configuration: {name}")


def validate_ace_music_identities(identities: dict[str, tuple[int, str]]) -> None:
    if any(identities.get(name) != expected for name, expected in ACE_MUSIC_LFS_FILES.items()):
        raise ValueError("ACE Music Flash weights or tokenizer data are unreviewed.")


def validate_qwen3_tts_codec(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("MLX-Audio speech tokenizer configuration is invalid.")
    validate_model_config(config)
    decoder = config.get("decoder_config")
    if decoder is None:
        decoder = {}
    declared_rate = config.get("decode_upsample_rate", 1920)
    if not isinstance(decoder, dict) or type(declared_rate) is not int or declared_rate < 1:
        raise ValueError("MLX-Audio speech tokenizer decoder geometry is invalid.")
    # The native tokenizer computes decoded lengths from the top-level rate,
    # while the decoder builds the waveform from these two lists of factors.
    decoder_rate = 1
    for factors in (
        decoder.get("upsample_rates", [8, 5, 4, 3]),
        decoder.get("upsampling_ratios", [2, 2]),
    ):
        if not isinstance(factors, list) or not factors:
            raise ValueError("MLX-Audio speech tokenizer decoder geometry is invalid.")
        for factor in factors:
            if type(factor) is not int or not 1 <= factor <= declared_rate // decoder_rate:
                raise ValueError("MLX-Audio speech tokenizer decoder geometry is invalid.")
            decoder_rate *= factor
    if decoder_rate != declared_rate:
        raise ValueError("MLX-Audio speech tokenizer decoder geometry is invalid.")


def selected_files(files, config: dict, task: str | None) -> tuple[str, ...]:
    validate_config(config, task)
    names = tuple(sorted(files))
    if (
        len(names) > 10_000
        or len(set(names)) != len(names)
        or any(
            not isinstance(name, str)
            or len(name) > 1024
            or "\\" in name
            or PurePosixPath(name).is_absolute()
            or any(part in {"", ".", ".."} for part in name.split("/"))
            for name in names
        )
    ):
        raise ValueError("MLX-Audio file layout is invalid.")
    binding = capability(config, task)
    if binding["family"] == ACE_MUSIC_ARCHITECTURE:
        if not set(ACE_MUSIC_FILES).issubset(names):
            raise ValueError("ACE Music Flash companion model data is missing.")
        return ACE_MUSIC_FILES
    selected = tuple(name for name in names if PurePosixPath(name).suffix in SAFE_SUFFIXES)
    if "config.json" not in selected or not any(name.endswith(".safetensors") for name in selected):
        raise ValueError("MLX-Audio safe model data is incomplete.")
    if not set(binding["requiredFiles"]).issubset(selected):
        raise ValueError("MLX-Audio companion model data is missing.")
    if binding["family"] == "qwen3_tts":
        codec_directory = PurePosixPath(QWEN3_TTS_CODEC_CONFIG).parent
        codec_weights = any(
            PurePosixPath(name).parent == codec_directory and name.endswith(".safetensors")
            for name in selected
        )
        model_weights = any(
            "/" not in name and name.endswith((".safetensors", ".npz")) for name in selected
        )
        if QWEN3_TTS_CODEC_CONFIG not in selected or not codec_weights or not model_weights:
            raise ValueError("MLX-Audio Qwen3-TTS model or speech tokenizer data is missing.")
    return selected
