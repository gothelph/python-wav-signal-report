import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from main import analyze


class WAVTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "signal.wav"

    def write(self, samples, channels=1, width=2, rate=8000):
        with wave.open(str(self.path), "wb") as output:
            output.setnchannels(channels)
            output.setsampwidth(width)
            output.setframerate(rate)
            output.writeframes(struct.pack("<" + ("B" if width == 1 else "h") * len(samples), *samples))

    def test_unsigned_silence(self):
        self.write([128] * 20, width=1)
        report = analyze(self.path)
        self.assertEqual(report["overall"][0]["rms"], 0)
        self.assertIsNone(report["overall"][0]["rms_dbfs"])
        self.assertEqual(report["overall"][0]["dc_offset"], 0)

    def test_pcm_statistics(self):
        self.write([0, 32767, -32768, 0])
        stats = analyze(self.path)["overall"][0]
        self.assertAlmostEqual(stats["rms"], math.sqrt((1 + (32767/32768)**2) / 4), places=6)
        self.assertEqual(stats["full_scale_samples"], 2)
        self.assertEqual(stats["zero_crossings"], 1)

    def test_stereo_channels(self):
        self.write([0, 32767, 0, 32767], channels=2)
        overall = analyze(self.path)["overall"]
        self.assertEqual(overall[0]["rms"], 0)
        self.assertAlmostEqual(overall[1]["rms"], 32767/32768, places=6)

    def test_window_boundaries(self):
        self.write([0] * 80 + [32767] * 80)
        windows = analyze(self.path, 10)["windows"]
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0]["channels"][0]["rms"], 0)
        self.assertEqual(windows[1]["channels"][0]["full_scale_samples"], 80)

    def test_truncated_and_invalid_rate(self):
        self.write([0, 1, 2])
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            analyze(self.path)
        self.write([0], rate=4000)
        with self.assertRaises(ValueError):
            analyze(self.path)


if __name__ == "__main__":
    unittest.main()
