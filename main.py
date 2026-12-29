"""Inspect PCM WAV files and report overall and windowed signal statistics."""
import argparse
import json
import math
import struct
import sys
import wave
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Statistics:
    count: int = 0
    total: float = 0.0
    squares: float = 0.0
    peak: float = 0.0
    clipped: int = 0
    crossings: int = 0
    previous_sign: int = 0

    def add(self, sample, scale):
        value = sample / scale
        self.count += 1
        self.total += value
        self.squares += value * value
        self.peak = max(self.peak, abs(value))
        self.clipped += sample in (-scale, scale - 1)
        sign = (sample > 0) - (sample < 0)
        if sign:
            if self.previous_sign and sign != self.previous_sign:
                self.crossings += 1
            self.previous_sign = sign

    def report(self):
        rms = math.sqrt(self.squares / self.count) if self.count else 0.0
        return {"samples": self.count, "peak": round(self.peak, 6), "rms": round(rms, 6),
                "rms_dbfs": round(20 * math.log10(rms), 6) if rms else None,
                "dc_offset": round(self.total / self.count, 6) if self.count else 0.0,
                "full_scale_samples": self.clipped, "zero_crossings": self.crossings}


def analyze(path, window_ms=1000):
    if type(window_ms) is not int or not 10 <= window_ms <= 10000:
        raise ValueError("window-ms must be an integer from 10 to 10000")
    with wave.open(str(path), "rb") as source:
        channels, width, rate, frames = source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getnframes()
        if source.getcomptype() != "NONE" or channels not in (1, 2) or width not in (1, 2):
            raise ValueError("supported format: uncompressed PCM, 8/16 bit, mono/stereo")
        if not 8000 <= rate <= 192000 or frames > 2000000:
            raise ValueError("sample rate: 8000..192000 Hz; at most 2000000 frames")
        window_frames = max(1, (rate * window_ms + 500) // 1000)
        if (frames + window_frames - 1) // window_frames > 20000:
            raise ValueError("too many windows; increase window-ms")
        overall = [Statistics() for _ in range(channels)]
        windows = []
        position = 0
        scale = 128 if width == 1 else 32768
        sample_format = "<" + ("B" if width == 1 else "h") * channels
        while position < frames:
            count = min(window_frames, frames - position)
            data = source.readframes(count)
            if len(data) != count * channels * width:
                raise ValueError("truncated WAV sample data")
            local = [Statistics() for _ in range(channels)]
            for frame in struct.iter_unpack(sample_format, data):
                for channel, raw in enumerate(frame):
                    sample = raw - 128 if width == 1 else raw
                    overall[channel].add(sample, scale)
                    local[channel].add(sample, scale)
            windows.append({"start_seconds": round(position / rate, 6),
                            "end_seconds": round((position + count) / rate, 6),
                            "channels": [stats.report() for stats in local]})
            position += count
        return {"sample_rate": rate, "channels": channels, "sample_width_bits": width * 8,
                "frames": frames, "duration_seconds": round(frames / rate, 6),
                "overall": [stats.report() for stats in overall], "windows": windows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--window-ms", type=int, default=1000)
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.file, args.window_ms), ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, wave.Error, EOFError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
