"""
Module  : TranscriberConfig.py
Package : src.transcribe
Purpose : Dataclass holding all configurable thresholds/params for MicTranscriber.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-08
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

from dataclasses import dataclass

# Nested config JSON schema (§3.1 of the Transcriber TASK.md): each top-level node
# maps to the dataclass fields it may populate, so `from_dict` doesn't hardcode them twice.
_MICROPHONE_FIELDS = ("input_device_index", "sample_rate", "channels", "frame_duration_ms")
_SPEECH_DETECTION_FIELDS = (
    "rms_threshold",
    "silence_threshold_ms",
    "pause_threshold_ms",
    "min_segment_duration_ms",
)
_MODEL_FIELDS = ("model_size", "device", "compute_type", "language")


@dataclass
class TranscriberConfig:
    """Microphone, speech-detection, model, and queue-sizing parameters for MicTranscriber."""

    rms_threshold: float = 500.0
    silence_threshold_ms: int = 800
    pause_threshold_ms: int = 300
    min_segment_duration_ms: int = 200
    frame_duration_ms: int = 30
    sample_rate: int = 16000
    channels: int = 1
    input_device_index: int | None = None
    model_size: str = "tiny"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str | None = "en"
    audio_q_maxsize: int = 200
    transcribe_q_maxsize: int = 20

    def __post_init__(self) -> None:
        """Validate threshold relationships and value ranges before any threads are spawned.

        pause_threshold_ms must stay strictly below silence_threshold_ms — otherwise the
        PAUSED state is unreachable and the flush-on-PAUSED mechanism never fires.
        """
        errors: list[str] = []

        if self.pause_threshold_ms >= self.silence_threshold_ms:
            errors.append(
                f"pause_threshold_ms ({self.pause_threshold_ms}) must be < "
                f"silence_threshold_ms ({self.silence_threshold_ms})"
            )
        if self.rms_threshold <= 0:
            errors.append(f"rms_threshold ({self.rms_threshold}) must be > 0")
        if self.frame_duration_ms <= 0:
            errors.append(f"frame_duration_ms ({self.frame_duration_ms}) must be > 0")
        if self.sample_rate <= 0:
            errors.append(f"sample_rate ({self.sample_rate}) must be > 0")
        if self.channels != 1:
            errors.append(f"channels ({self.channels}) must be 1 (mono required)")
        if self.min_segment_duration_ms < 0:
            errors.append(
                f"min_segment_duration_ms ({self.min_segment_duration_ms}) must be >= 0"
            )

        if errors:
            raise ValueError("Invalid TranscriberConfig: " + "; ".join(errors))

    @classmethod
    def from_dict(cls, raw: dict) -> "TranscriberConfig":
        """Build a TranscriberConfig from the nested microphone/speech_detection/model JSON
        schema (§3.1 of the Transcriber TASK.md). Unknown/absent keys fall back to defaults.
        """
        microphone = raw.get("microphone", {})
        speech_detection = raw.get("speech_detection", {})
        model = raw.get("model", {})

        kwargs = {}
        for field, node in (
            (_MICROPHONE_FIELDS, microphone),
            (_SPEECH_DETECTION_FIELDS, speech_detection),
            (_MODEL_FIELDS, model),
        ):
            for key in field:
                if key in node:
                    kwargs[key] = node[key]

        return cls(**kwargs)
