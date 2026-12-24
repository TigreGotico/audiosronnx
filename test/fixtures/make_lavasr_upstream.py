"""Write ``lavasr_upstream.npz``: what upstream computes for one excerpt, from its own code.

It needs torch 2.16.0 and torchaudio 2.11.1 (CPU builds), soundfile, ``ysharma3501/LavaSR`` at
33ac040, its vocos fork ``langtech-bsc/vocos`` at 451e522, and the weights of
``YatharthS/LavaSR`` at b98dc8b::

    python test/fixtures/make_lavasr_upstream.py WEIGHTS_DIR
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from LavaSR.denoiser.denoiser import LavaDenoiser
from LavaSR.enhancer.enhancer import LavaBWE

HERE = Path(__file__).resolve().parent


def main(weights: Path) -> None:
    speech, rate = sf.read(HERE.parent / "resources" / "speech16k.wav", dtype="float32")
    assert rate == 16000
    speech = torch.from_numpy(speech[8000:8000 + 16384])

    # the enhancer: 32 hops of 512 at 48 kHz
    wave48 = torchaudio.functional.resample(speech, 16000, 48000)[8192:8192 + 16384]
    bwe = LavaBWE(f"{weights}/enhancer_v2").bwe_model  # with the patched head of LavaSR
    seen = {}
    bwe.head.istft.register_forward_pre_hook(lambda _, args: seen.update(spec=args[0]))
    with torch.no_grad():
        mel = bwe.feature_extractor(wave48[None])
        audio = bwe.head(bwe.backbone(mel))

    # the denoiser: the spectrum that its torch.stft gives
    stft = torch.stft

    def record(*args, **kwargs):
        seen["denoiser"] = stft(*args, **kwargs)
        return seen["denoiser"]

    torch.stft = record
    with torch.no_grad():
        denoised = LavaDenoiser(f"{weights}/denoiser/denoiser.bin").infer(speech[None])
    torch.stft = stft

    np.savez_compressed(
        HERE / "lavasr_upstream.npz",
        wave48=wave48.numpy(), mel=mel[0].numpy(), spec=seen["spec"][0].numpy().astype(np.complex64),
        audio=audio[0].numpy(), wave16=speech.numpy(), denoiser_spec=seen["denoiser"][0].numpy(),
        denoised=denoised[0].numpy())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
