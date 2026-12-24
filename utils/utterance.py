"""Shared sentence preparation and end-of-speech checks for BreezyVoice."""

import logging
import re

from cosyvoice.utils.frontend_utils import contains_chinese
from utils.word_utils import always_augment_chars, char2phn, word_to_dataset_frequency

SAMPLE_RATE = 22050
TAIL_SAMPLES = round(SAMPLE_RATE * 0.30)
# Group repeated punctuation and closing quotes. Do not split a decimal number.
BOUNDARY = re.compile(r"""(?:[。？！!?]|(?<!\d)\.|\.(?!\d))+[」』”’"')）]*""")


def normalize_annotated(text, normalize_part):
    """Keep pronunciation tags attached to the character immediately preceding them."""
    parts = re.split(r"(\[[^\[\]]*\])", text.strip())
    for i in range(0, len(parts), 2):
        raw = parts[i].strip()
        if not raw:
            parts[i] = ""
            continue
        normalized = normalize_part(raw).strip()
        if i + 1 < len(parts) and not raw.endswith(("。", ".", "、", "，", ",")):
            # Some frontends append a stop to each fragment. Never strip a spoken character.
            normalized = normalized.rstrip("。、.，,")
        parts[i] = normalized
    return "".join(parts)


def get_bopomofo_rare(text, converter):
    predictions = converter(text)
    if not predictions or len(predictions[0]) != len(text):
        # An unaligned annotation is less useful than preserving the complete source.
        logging.getLogger(__name__).warning("Skipping unaligned pronunciation predictions")
        return text

    result = []
    for i, char in enumerate(text):
        result.append(char)
        reading = predictions[0][i]
        if not reading or text.startswith("[", i + 1):
            continue
        count = word_to_dataset_frequency[char]
        alternatives = char2phn[char]
        unusual = len(alternatives) >= 2 and reading != alternatives[0]
        if count < 500 or (unusual and (count < 10000 or char in always_augment_chars)):
            result.append(f"[:{reading}]")
    return "".join(result)


def sentences(text):
    """Add a terminal cue only to an unterminated synthesis target, never the prompt."""
    chunks = []
    start = 0
    for boundary in BOUNDARY.finditer(text):
        if text[start : boundary.start()].strip():
            chunks.append(text[start : boundary.end()].strip())
        start = boundary.end()
    last = text[start:].strip().rstrip("，,、；;：:").rstrip()
    if last:
        chunks.append(last + ("。" if contains_chinese(last) else "."))
    if not chunks:
        raise ValueError("No text to synthesize")
    return chunks


def active_at_end(audio):
    """Heuristic only. Require sustained energy in both final 20 ms windows."""
    import torch

    window = SAMPLE_RATE // 50
    if audio.size(-1) < window * 2:
        return False
    end = audio[..., -2 * window :].float().reshape(-1, 2, window)
    rms = end.square().mean(dim=(0, 2)).sqrt()
    threshold = max(0.01, 0.35 * torch.mean(audio.float().square()).sqrt().item())
    return rms.min().item() > threshold


def render_speech(text, render, *, retry_active_end=True):
    """Render each sentence once, with at most one extra attempt for the last."""
    import torch

    chunks = sentences(text)
    waves = [render(chunk) for chunk in chunks]
    original = waves[-1]
    if retry_active_end and active_at_end(original):
        try:
            candidate = render(chunks[-1])
        except RuntimeError:
            logging.getLogger(__name__).warning("Final sentence retry failed, keeping the original")
            candidate = original
        # A quieter ending alone is insufficient: reject shorter speech or a long repetition.
        n = original.size(-1)
        if n < candidate.size(-1) <= n * 1.3 + SAMPLE_RATE // 2 and not active_at_end(candidate):
            # Look for sustained signal past the original endpoint, not just added silence.
            frame = SAMPLE_RATE // 50
            extension = candidate[..., n:].float()
            if (
                extension.size(-1) >= frame
                and extension.unfold(-1, frame, frame).square().mean(-1).max().item() > 0.0001
            ):
                waves[-1] = candidate
    # Never trim or fade spoken samples. Add playback margin once per output file.
    return torch.nn.functional.pad(torch.cat(waves, dim=-1), (0, TAIL_SAMPLES))
