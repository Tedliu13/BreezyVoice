# Copyright (c) 2021 Mobvoi Inc. (authors: Binbin Zhang)
#               2024 Alibaba Inc (authors: Xiang Lyu)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json

import torchaudio


def read_lists(list_file):
    lists = []
    with open(list_file, 'r', encoding='utf8') as fin:
        for line in fin:
            lists.append(line.strip())
    return lists

def read_json_lists(list_file):
    lists = read_lists(list_file)
    results = {}
    for fn in lists:
        with open(fn, 'r', encoding='utf8') as fin:
            results.update(json.load(fin))
    return results


class AudioTooLong(ValueError):
    pass


def load_wav(wav, target_sr, *, max_seconds=None):
    if max_seconds is None:
        speech, sample_rate = torchaudio.load(wav)
    else:
        # Probe the rate only. FFmpeg's torchaudio.info may decode the entire
        # stream when the container does not advertise a frame count.
        if "ffmpeg" in torchaudio.list_audio_backends():
            reader = torchaudio.io.StreamReader(wav)
            if reader.default_audio_stream is None:
                raise ValueError("No audio stream")
            rate = int(reader.get_src_stream_info(reader.default_audio_stream).sample_rate)
            del reader
        else:
            rate = torchaudio.info(wav).sample_rate
        if rate <= 0:
            raise ValueError("Invalid audio sample rate")
        # Decode one extra frame so the limit never silently truncates audio.
        speech, sample_rate = torchaudio.load(wav, num_frames=rate * max_seconds + 1)
        if sample_rate != rate or not speech.size(1):
            raise ValueError("Invalid audio stream")
        if speech.size(1) > sample_rate * max_seconds:
            raise AudioTooLong

    speech = speech.mean(dim=0, keepdim=True)
    if sample_rate != target_sr:
        assert sample_rate > target_sr, f'wav sample rate {sample_rate} must be greater than {target_sr}'
        speech = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_sr)(speech)
    return speech

def speed_change(waveform, sample_rate, speed_factor: str):
    effects = [
        ["tempo", speed_factor],  # speed_factor
        ["rate", f"{sample_rate}"]
    ]
    augmented_waveform, new_sample_rate = torchaudio.sox_effects.apply_effects_tensor(
        waveform,
        sample_rate,
        effects
    )
    return augmented_waveform, new_sample_rate
