"""Ending regression tests use existing PCM from data/example.wav, not a model download."""

import unittest
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import api
from utils.utterance import (
    SAMPLE_RATE,
    TAIL_SAMPLES,
    active_at_end,
    get_bopomofo_rare,
    normalize_annotated,
    render_speech,
    sentences,
)


class TextTests(unittest.TestCase):
    def test_missing_or_repeated_punctuation(self):
        for text, expected in [
            ("今天天氣真好", ["今天天氣真好。"]),
            ("好。", ["好。"]),
            ("第一句。下一句", ["第一句。", "下一句。"]),
            ("來了嗎？！", ["來了嗎？！"]),
            ("他說「好！」", ["他說「好！」"]),
            ("氣溫下降，", ["氣溫下降。"]),
            ("Version 1.5", ["Version 1.5."]),
            ("好[:ㄏㄠ3]", ["好[:ㄏㄠ3]。"]),
        ]:
            with self.subTest(text=text):
                self.assertEqual(sentences(text), expected)

    def test_manual_reading_never_loses_a_character(self):
        text = "好[:ㄏㄠ3]棒[:ㄅㄤ4]"
        self.assertEqual(normalize_annotated(text, str.strip), text)
        self.assertEqual(normalize_annotated(text, lambda s: s + "。"), text)
        self.assertEqual(get_bopomofo_rare(text, lambda s: [["ㄏㄠ3"] + [None] * (len(s) - 1)]), text)

    def test_short_predictions_do_not_truncate_source(self):
        with self.assertLogs("utils.utterance", level="WARNING"):
            self.assertEqual(get_bopomofo_rare("颱風警報", lambda _: [[None] * 3]), "颱風警報")


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchaudio"), "requires inference audio dependencies"
)
class WaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torchaudio

        source = Path(__file__).resolve().parents[1] / "data" / "example.wav"
        audio, rate = torchaudio.load(str(source))
        cls.audio = torchaudio.functional.resample(audio, rate, SAMPLE_RATE)
        cls.cut = cls.audio[..., : -round(SAMPLE_RATE * 0.7)]

    def check_audio(self, output, expected):
        import torch

        self.assertEqual(output.shape[-1], expected.shape[-1] + TAIL_SAMPLES)
        self.assertTrue(torch.equal(output[..., :-TAIL_SAMPLES], expected))
        self.assertEqual(output[..., -TAIL_SAMPLES:].count_nonzero().item(), 0)

    def test_only_last_segment_retried_when_still_active(self):
        import torch

        self.assertTrue(active_at_end(self.cut))
        self.assertFalse(active_at_end(self.audio))
        render = Mock(side_effect=[self.cut, self.cut, self.audio])
        wav = render_speech("第一句。第二句", render)
        self.assertEqual(
            [c.args[0] for c in render.call_args_list], ["第一句。", "第二句。", "第二句。"]
        )
        self.check_audio(wav, torch.cat([self.cut, self.audio], dim=-1))

    def test_shorter_failed_or_still_clipped_retry_keeps_first(self):
        import torch

        for second in (
            self.audio[..., :1000],
            self.cut,
            torch.zeros_like(self.audio),
            RuntimeError("test"),
        ):
            render = Mock(side_effect=[self.cut, second])
            self.check_audio(render_speech("測試", render), self.cut)
            self.assertEqual(render.call_count, 2)
        render = Mock(return_value=self.cut)
        self.check_audio(render_speech("測試", render, retry_active_end=False), self.cut)
        render.assert_called_once()

    def test_api_wav_roundtrip_preserves_every_sample(self):
        import torch
        import torchaudio

        render = Mock(return_value=self.audio)

        def infer(text, prompt, reference):
            self.assertEqual(prompt, "原始逐字稿")
            return {"tts_speech": render_speech(text, render)}

        model = SimpleNamespace(
            frontend=SimpleNamespace(text_normalize_new=lambda s, split: s),
            inference_zero_shot_no_normalize=infer,
        )
        payload = api.synthesize_wav_bytes(
            model, None, "原始逐字稿", "最後一字", lambda s: [[None] * len(s)]
        )
        render.assert_called_once_with("最後一字。")
        decoded, rate = torchaudio.load(BytesIO(payload))
        self.assertEqual(rate, SAMPLE_RATE)
        baseline = BytesIO()
        torchaudio.save(baseline, self.audio, SAMPLE_RATE, format="wav")
        baseline.seek(0)
        original, _ = torchaudio.load(baseline)
        self.assertTrue(torch.equal(decoded[..., : original.shape[-1]], original))
        self.check_audio(decoded, original)
