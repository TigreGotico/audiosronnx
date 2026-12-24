"""Write ``metadenoiser_upstream.npz``: two clips and what upstream ``dns48`` returns for them.

    python test/fixtures/make_metadenoiser_upstream.py

Needs torch and the ``denoiser`` package 0.1.5, which downloads the ``dns48`` checkpoint.
Upstream receives each clip at its true length, as ``denoiser.enhance`` passes it.
"""
import os

import numpy as np
import soundfile as sf
import torch
from denoiser import pretrained

HERE = os.path.dirname(os.path.abspath(__file__))
speech = sf.read(os.path.join(HERE, "..", "resources", "speech16k.wav"), dtype="float32")[0]
noisy = speech + 0.02 * np.random.RandomState(42).randn(speech.size)
silence = np.zeros(8000)
clips = {"speech": noisy[16000:32000],                                     # 1 s
         "silent_ends": np.concatenate([silence, noisy[16000:32000], silence])}  # 2 s

model = pretrained.dns48().eval()
arrays = {}
for name, clip in clips.items():
    clip = clip.astype(np.float16)
    with torch.no_grad():
        out = model(torch.from_numpy(clip.astype(np.float32))[None, None])[0, 0]
    arrays[f"{name}_in"] = clip
    arrays[f"{name}_out"] = out.numpy().astype(np.float16)
np.savez_compressed(os.path.join(HERE, "metadenoiser_upstream.npz"), **arrays)
