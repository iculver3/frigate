"""Live audio evidence for threshold and classifier alert rules."""

from dataclasses import dataclass

from frigate.alert_rules.store import Rule
from frigate.const import AUDIO_DURATION

# Allow capture jitter, but never advance a timer just because time passed.
MAX_CHUNK_AGE = 3 * AUDIO_DURATION


@dataclass(frozen=True)
class AudioChunk:
    camera: str
    stamp: float
    sequence: int
    rms: float
    events: tuple[tuple[str, float, str], ...]


@dataclass
class LoudRun:
    rule: Rule
    first: AudioChunk
    last: AudioChunk
    notified: bool = False

    def continues(self, rule: Rule, chunk: AudioChunk) -> bool:
        """Require consecutive samples from the same capture and rule revision."""
        return (
            self.rule is rule
            and chunk.sequence == self.last.sequence + 1
            and 0 < chunk.stamp - self.last.stamp <= MAX_CHUNK_AGE
        )

    def duration(self) -> float:
        """Count no more than the observed PCM time or the elapsed wall time."""
        return min(
            self.last.stamp - self.first.stamp,
            (self.last.sequence - self.first.sequence) * AUDIO_DURATION,
        )
