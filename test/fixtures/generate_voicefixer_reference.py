#!/usr/bin/env python
"""Write ``voicefixer_reference.npz``: what upstream VoiceFixer gives for one short clip.

The reference for ``test/test_voicefixer_upstream.py``. It holds:

- ``clip``: 1 s of speech at 44.1 kHz (16-bit), with 0.2 s of digital silence;
- ``mel``: the mel magnitudes that upstream's torch front end gives its network for ``clip``;
- ``output``: samples 44100 to 88199 of upstream's restored output (16-bit) for ``clip``
  repeated to 220500 samples, which is exactly the 501 frames of the ONNX window;
- ``excess``: the samples that the vocoder returns beyond the input length.

Usage, with torch 2.5.1 (CPU; upstream needs ``torch.jit.script``), librosa 1.0.1,
torchlibrosa 0.1.0, matplotlib and scipy installed, and a checkout of https://github.com/haoheliu/voicefixer at aae2253 on ``PYTHONPATH``. Upstream
downloads its two checkpoints (625 MB) into ``~/.cache/voicefixer`` at the first import::

    PYTHONPATH=voicefixer-checkout:. python test/fixtures/generate_voicefixer_reference.py
"""
from pathlib import Path

import numpy as np
from voicefixer import VoiceFixer

from audiosronnx._kaiser import kaiser_resample
from audiosronnx.audio import read_wav

HERE = Path(__file__).parent


def main() -> None:
    speech, rate = read_wav(str(HERE.parent / "resources" / "speech16k.wav"))
    clip = kaiser_resample(speech[:rate], rate, 44100)
    clip[20000:28820] = 0.0
    clip = np.round(np.clip(clip, -1.0, 1.0) * 32767).astype(np.int16)
    x = clip.astype(np.float32) / 32768.0

    upstream = VoiceFixer()
    _, mel = upstream._pre(upstream._model, x, False)

    raw = []

    def vocoder(mel_hat):
        raw.append(upstream._model.vocoder(mel_hat, cuda=False))
        return raw[-1]

    long = np.tile(x, 5)
    output = upstream.restore_inmem(long, your_vocoder_func=vocoder).reshape(-1)
    np.savez_compressed(
        HERE / "voicefixer_reference.npz",
        clip=clip,
        mel=mel[0, 0].numpy().astype(np.float32),
        output=np.round(np.clip(output[44100:88200], -1.0, 1.0) * 32767).astype(np.int16),
        excess=np.array(raw[0].shape[-1] - long.size),
    )
    print("frames", mel.shape[2], "excess", raw[0].shape[-1] - long.size,
          "output peak", float(np.abs(output).max()))


if __name__ == "__main__":
    main()
