"""Write ``apbwe_front_end.npz``: what upstream AP-BWE feeds its network for three clips.

    python test/fixtures/make_apbwe_front_end.py <AP-BWE checkout>

The checkout is https://github.com/yxlu-0102/AP-BWE at 751710f22404. Needs torch and
torchaudio. The resampling calls are those of ``inference/inference_48k.py``, and the
STFT is ``amp_pha_stft`` of the checkout.
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as aF

sys.path.insert(0, sys.argv[1])
from datasets.dataset import amp_pha_stft  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
speech16k = sf.read(os.path.join(HERE, "..", "resources", "speech16k.wav"), dtype="float32")[0]
speech8k = sf.read(os.path.join(HERE, "..", "resources", "speech8k.wav"), dtype="float32")[0]
# 50 ms of voiced speech at each rate; the 44.1 kHz clip reuses the 16 kHz samples
clips = {8000: speech8k[8000:8400], 16000: speech16k[16000:16800], 44100: speech16k[16000:18205]}

arrays = {}
for rate, x in clips.items():
    lr = aF.resample(torch.from_numpy(x)[None], orig_freq=rate, new_freq=12000)
    lr = aF.resample(lr, orig_freq=12000, new_freq=48000)
    spectrum = amp_pha_stft(lr, 1024, 80, 320)[2][0]  # [F, T, real and imaginary]
    arrays[f"x{rate}"] = x
    arrays[f"spectrum{rate}"] = torch.view_as_complex(spectrum[:, ::4].contiguous()).numpy()
np.savez_compressed(os.path.join(HERE, "apbwe_front_end.npz"), **arrays)
