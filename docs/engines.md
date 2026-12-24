# Bandwidth-extension engines
<!-- agent-hint
covers: every bandwidth-extension engine, the measured board, precision
source: audiosronnx/engines/, audiosronnx/api.py, benchmarks/
generated: the table between the benchmark markers (benchmarks/render.py)
verify: python3 -c "import audiosronnx as a;t=open('docs/engines.md').read();m=[e for e in a.available_models() if e not in a.available_denoisers() and '## '+e not in t];print(m);assert not m"
see: docs/index.md
-->

Every engine here takes narrowband or low-fidelity speech and produces **48 kHz** output
through `load_sr()`. They differ in how much they invent, how much they cost, and whether
they merely extend the band or resynthesise the speech outright.

| Engine | Input | License |
|--------|-------|---------|
| [lavasr](#lavasr) (default) | 8–48 kHz | Apache-2.0 |
| [novasr](#novasr) | 16 kHz | Apache-2.0 |
| [flowhigh](#flowhigh) | any | MIT |
| [hifiganbwe](#hifiganbwe) | any | MIT |
| [apbwe](#apbwe) | any (12 kHz band) | MIT |
| [sidon](#sidon) | 16 kHz | MIT |
| [callenhancer](#callenhancer) | 8–16 kHz | CC-BY-NC-4.0 |

The [measured board](#measured-board) gives the speed (RTF) and the size of each engine it
scores.

## Choosing

- **General purpose**: `lavasr`. It accepts any rate from 8 to 48 kHz, preserves the
  original low band through a Linkwitz-Riley merge.
- **Tight footprint**: `novasr` or `hifiganbwe`.
- **Amplitude and phase prediction**: `apbwe`.
- **Damaged, not only narrowband**: `sidon` or `callenhancer`. These *resynthesise*
  speech rather than extend its band, which fixes codec artefacts and noise that a
  bandwidth extender cannot, at a much higher cost.
- **Telephony specifically**: `callenhancer`, trained on G.711/GSM call audio.

A restoration engine reconstructs the signal, so its output is **enhanced-real**, not
ground truth. That is fine as an acoustic-model target and fine for listening; treat any
high band it produces as invented.

## Measured board

The board scores each engine on the same clips of **VCTK**, at 8 and at 16 kHz input, against
the 48 kHz original. [benchmark.md](benchmark.md) gives the clip set, the metrics and the
commands. A table marked **Provisional** comes from 2 to 4 clips, earlier engine versions and an
earlier metrics version. Do not choose an engine from it.

```bash
python -m benchmarks.run --engine input --condition sr8k
python -m benchmarks.run --engine lavasr --condition sr8k
python -m benchmarks.render
```

SIGMOS scores the output alone. LSD and mel-L1 measure how near the output is to the true
full band. A generative engine (`sidon`, `callenhancer`, `flowhigh`) can score well on SIGMOS
and badly on LSD, because it makes plausible high-frequency detail. Rank generative engines
on SIGMOS and filtering engines on LSD.

<!-- benchmark:sr:start -->

_**Provisional — full run pending.** Smoke subset only._ Scored with `speechonnxmetrics`; dataset `sanchit-gandhi/vctk`, rev `73ef4ee7d4`, 8000 Hz input, seed 1234, 4 files, 2026-11-26.

**Old result:** a smoke run of 4 files with an older harness. The metrics version is not recorded, and the SigMOS values are not comparable with current scores.

| Engine | SIGMOS | LSD↓ | mel-L1↓ | Spk-sim | RTF | Size | License |
|---|---|---|---|---|---|---|---|
| **hifiganbwe** — SOTA (measured) | 2.849 | 9.731 | 0.456 | — | 3.137× | 4.2 MB | MIT |
| **novasr** | 2.703 | 29.460 | 0.745 | — | 0.459× | 229 KB | Apache-2.0 |
| **lavasr** | 2.280 | 39.911 | 3.195 | — | 0.278× | 56.0 MB | Apache-2.0 |

Higher is better except columns marked ↓. Non-reference MOS (DNSMOS, SIGMOS) scores the output alone; intrusive columns compare against the clean reference. `Spk-sim` is speaker-embedding cosine — a low value flags an engine that resynthesised a different-sounding voice.

<!-- benchmark:sr:end -->

## lavasr

Vocos-based bandwidth extension with a Linkwitz-Riley spectral merge that keeps the
original low band intact, plus an optional UL-UNAS denoiser stage. Accepts any input rate
from 8 to 48 kHz. All spectral DSP (STFT, ISTFT, mel filterbank, resampling, merge)
runs in numpy/scipy.

```python
sr = load_sr("lavasr", denoise=True, cutoff_hz=6000)
```

- `denoise` (bool): run the UL-UNAS denoiser before extension. The denoiser runs once over
  the whole clip, as upstream does. It needs the model revision that the package pins, or a
  later one: an older `revision` fails.
  On a short clip it can remove most of the speech: one cut of 1.5 s lost 13 dB. Give it 2 s
  or more, with some audio before the speech, or set `denoise=False`.
  It can also mute speech that was upsampled before the call: see
  [Denoise on audio with an empty upper band](#denoise-on-audio-with-an-empty-upper-band).
- `cutoff_hz` (int): crossover for the spectral merge. By default the engine measures it on
  each clip. See [Operating envelope](#operating-envelope-of-lavasr-and-novasr).

The memory of the engine grows with the length of the clip. A clip of 10 minutes takes about
5.6 GB, with or without the denoiser. Cut a longer recording into parts.

## novasr

A small conv1d / BigVGAN-snake generator that upsamples 16 kHz to 48 kHz in one
time-domain pass. It is light on memory and suits on-device use. The [measured board](#measured-board) gives its
speed and size.

## Operating envelope of lavasr and novasr

### Input rate and bandwidth

The two engines resample the input to 16 kHz. They drop all content above 8 kHz, also for a
48 kHz file, and give 48 kHz output. Do not use them on audio that has a real band above
8 kHz. Neither engine detects or rejects an input.

`lavasr` keeps the 16 kHz signal below the cutoff and takes the enhancer output above it.
The cutoff is the highest frequency within 60 dB of the spectral peak of the clip.
Frequencies below 200 Hz do not set the peak, so rumble and hum below 200 Hz do not lower
the cutoff. It is never more than 8 kHz or half of the input rate. A 48 kHz file whose speech stops at
7.5 kHz gets a cutoff near 7.5 kHz. The level of a frequency is that of its k-th loudest
32 ms frame. k is 5 % of the frame count, from 1 to 8.

Synthesis replaces real content that is above the measured edge and more than 60 dB below
the peak.

- Noise within 60 dB of the peak counts as signal, so a noisy clip can get the maximum
  cutoff. `denoise=True` measures the cutoff after the denoiser.
- A click in a clip shorter than about 1.5 s can raise the cutoff, up to the maximum.
- Sound shorter than 8 frames (about 0.15 s) does not set the edge of a long clip.
- A gap stays empty if the cutoff is above the true band edge of the input.
- Noise with energy above 200 Hz that is much louder than the speech can lower the cutoff.
  Examples are wind, an engine, and hum with harmonics. Synthesis then replaces real speech.
  Set `cutoff_hz=8000` to keep the full input band.
- If you know the band edge, set `cutoff_hz`.

The crossfade at the cutoff is 1024 FFT bins of the whole clip. That is about 340 Hz for a
3 s clip, and it is wider for a shorter clip.

`novasr` is a 16 kHz to 48 kHz upsampler, as its
[model card](https://huggingface.co/YatharthS/NovaSR) states. The model makes the whole
output waveform. The adapter does not merge the input band back, and it has no option to
add only the high band to your signal.

### Denoise on audio with an empty upper band

`lavasr` with `denoise=True` can make speech almost silent when nothing is above 4 kHz. An
example is 8 kHz speech that a steep resampler upsampled to 16 kHz or 48 kHz before the call.
The denoiser reads the logarithm of each frequency bin. Upstream LavaSR does the same.

On three clips, the output was about 50 dB to 60 dB below the input for such audio, and at most
0.4 dB below it for the same speech at 8 kHz.

Give the clip at its own sample rate. If the file was upsampled before, resample it back to
8 kHz before the call, or set `denoise=False`.

### Output level and peaks

Neither engine normalises loudness or sets a ceiling. `lavasr` clips its output to [-1, 1].
The output peak can be higher than the input peak. If clipping matters, decrease the input
level.

### Intelligibility and speaker identity

The [measured board](#measured-board) has no intelligibility metric for bandwidth extension.
A table marked Provisional also has no speaker similarity for `lavasr` or `novasr`, and its
`lavasr` row does not describe the current engine.

## hifiganbwe

HiFi-GAN+ (Su et al., ICASSP 2021): bandlimited kaiser interpolation to 48 kHz followed by
a non-causal WaveNet that reconstructs the high band. Time-domain, no spectral front-end, accepts any input rate.

## apbwe

AP-BWE (Lu et al.): dual-ConvNeXt amplitude-and-phase prediction in the STFT domain. The packaged checkpoint is
the 12 kHz→48 kHz model.

The input is resampled to 12 kHz and back to 48 kHz with the torchaudio default resampler, as upstream does.
The model fills the band above the low-pass of that resampler.

## flowhigh

FLowHigh (Yun et al., ICASSP 2025): bandwidth extension by **conditional flow matching**.
Instead of denoising over tens of diffusion steps it learns a velocity field and integrates
it over four Euler steps, which is what makes a generative super-resolution model practical
on CPU at all. A BigVGAN vocoder turns the resulting mel back into 48 kHz audio.

```python
sr = load_sr("flowhigh")
sr = load_sr("flowhigh", steps=8)      # more Euler steps: more compute, more fidelity
sr = load_sr("flowhigh", seed=None)    # upstream's non-reproducible sampling
sr = load_sr("flowhigh", merge=False)  # return the vocoder output unmerged
```

- `steps`: Euler steps (default 4, upstream's setting). Cost scales linearly.
- `seed`: the sampler starts from `mel(cond) + eps`. Upstream draws `eps` freshly each
  run, so its output is not reproducible; this engine seeds it by default.
- `merge`: keep the input's own low band and take only the reconstructed high band, the
  same idea as lavasr's spectral merge. On by default.

It is generative, so it *invents* the high band rather than estimating it: expect plausible
detail rather than a faithful reconstruction, and treat the result as enhanced-real. Two
graphs and four network evaluations per utterance make it slow, so use it for offline work,
not interactive use.

## sidon

Sidon (SARULab-Speech): full speech *restoration*. An 8-layer w2v-BERT 2.0 feature
predictor, LoRA-adapted to denoise SSL representations, feeds a DAC vocoder that
resynthesises clean 48 kHz audio from degraded 16 kHz input. The SeamlessM4T log-mel
front-end runs in numpy; the feature extractor ships int8-quantized.

It is slower than the bandwidth extenders, so it suits offline dataset work rather than
interactive use.

## callenhancer

CallEnhancer (Scicom-intl): call-centre and telephony restoration. The same two-graph
shape as sidon, but with the *full* 24-layer w2v-BERT 2.0 feature predictor (LoRA merged
into the base weights) driving a DAC vocoder, trained on narrowband,
codec'd call audio (G.711/GSM, 8–16 kHz).

```python
sr = load_sr("callenhancer")                     # fp32 feature extractor
sr = load_sr("callenhancer", precision="int8")   # ~4x smaller, audibly lossy
sr = load_sr("callenhancer", chunk_seconds=60)   # window very long calls
```

- `precision`: `"fp32"` (default) or `"int8"`. See [Precision](#precision).
- `chunk_seconds`: `0` (default) runs one length-invariant pass. A positive value windows
  the audio with a 2 s crossfaded overlap, trading a little seam overhead for much lower
  peak memory on long calls, since attention is O(T²). The smallest positive value is
  `4`. A smaller, negative or non-finite value raises `ValueError`. The value is rounded to a
  whole feature frame of 20 ms. The compute is about
  `chunk_seconds / (chunk_seconds - 2)` times that of one pass. That is 2 times at `4` and
  1.03 times at `60`.

The ONNX weights are **CC-BY-NC-4.0**: that covers the model, not audio restored with it.

## Precision

Both transformer engines can ship an int8-quantized feature extractor. Quantization cost
scales with encoder depth, so it is a per-engine decision:

| Engine | Encoder depth | Default feature extractor |
|--------|---------------|---------------------------|
| sidon | 8 layers | int8 |
| callenhancer | 24 layers | **fp32** |

Per-layer rounding error accumulates with depth. Sidon's shallow encoder quantizes
cleanly. CallEnhancer's 24-layer encoder loses audible quality in int8, so it defaults to
fp32, whose weights ride in an external `.onnx.data` sidecar fetched automatically
alongside the graph.

Decoders always ship fp32 — the DAC vocoder is small and quantizes poorly.

## Attribution

lavasr and novasr derive from [LavaSR](https://github.com/ysharma3501/LavaSR) and
[NovaSR](https://github.com/ysharma3501/NovaSR) by Yatharth Sharma (Apache-2.0);
hifiganbwe from [brentspell/hifi-gan-bwe](https://github.com/brentspell/hifi-gan-bwe)
(MIT); apbwe from [yxlu-0102/AP-BWE](https://github.com/yxlu-0102/AP-BWE) (MIT); sidon
from [sarulab-speech/Sidon](https://github.com/sarulab-speech/Sidon) (MIT); callenhancer
from [Scicom-intl/CallEnhancer](https://huggingface.co/Scicom-intl/CallEnhancer)
(CC-BY-NC-4.0).

---

[← Prev](separation.md) · [Home](index.md) · [Next →](api.md)
