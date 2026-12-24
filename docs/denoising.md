# Denoising
<!-- agent-hint
covers: every denoise engine, the measured board, how to choose one
source: audiosronnx/engines/, audiosronnx/api.py, benchmarks/
generated: the tables between the benchmark markers (benchmarks/render.py)
verify: python3 -c "import re,audiosronnx as a;t=open('docs/denoising.md').read();m=[d for d in a.available_denoisers() if '## '+d not in t];print(m);assert not m"
see: docs/index.md
-->

A denoiser removes background noise and **does not add a high band**. It returns audio at
the rate of its model, which can differ from the input rate. That makes it a different job
from bandwidth extension, and it lives behind its own entry point:

```python
from audiosronnx import load_denoise

dn = load_denoise("dpdfnet")
clean, rate = dn.denoise("noisy_call.wav")

dn.denoise_file("in.wav", "clean.wav")
dn.denoise_dir("clips_in/", "clips_out/")
```

`load_denoise()` rejects a bandwidth-extension engine, so a bandwidth extender cannot be
loaded as a denoiser by accident.

| Engine | Rate | License | Notes |
|--------|------|---------|-------|
| [dpdfnet](#dpdfnet) (default) | 8 / 16 / 48 kHz, from the input rate | Apache-2.0 | streaming, 8 variants, no extra deps |
| [mossformer2](#mossformer2) | **48 kHz** | Apache-2.0 | fullband |
| [frcrn](#frcrn) | 16 kHz | Apache-2.0 | complex mask, two stacked UNets |
| [mpsenet](#mpsenet) | 16 kHz | MIT | parallel magnitude + phase |
| [gtcrn](#gtcrn) | 16 kHz | MIT | ultra-light, on-device |
| [cmgan](#cmgan) | 16 kHz | MIT | conformer metric-GAN |
| [metadenoiser](#metadenoiser) | 16 kHz | **CC-BY-NC-4.0** | time-domain Demucs; non-commercial weights |
| [mossformergan](#mossformergan) | 16 kHz | Apache-2.0 | MossFormer metric-GAN |
| [voicefixer](#voicefixer) | 44.1 kHz | MIT | general *restoration*, not denoising alone |
| [voiceisolator](#voiceisolator) | 16 kHz | Apache-2.0 | keeps one speaker, removes other voices; streaming |
| [inworld](#inworld) | **48 kHz** | Apache-2.0 | keeps the main speaker; attention and Mamba; heavy |
| [unipase](#unipase) | 16 kHz | Apache-2.0 | *universal enhancement*: noise + reverb, generative WavLM |
| [deepfilternet](#deepfilternet) | 48 kHz | MIT | needs the `deepfilternet` extra |

The board below gives the measured size of each engine it scores.

## Measured board

The board scores each engine on the same clips of the **VoiceBank-DEMAND** test set, which
has two speakers: as published, mixed again at 0, 5, 10 and 20 dB SNR, and with no noise.
[benchmark.md](benchmark.md) gives the conditions, the metrics and the commands. A table
marked **Provisional** comes from 2 to 4 clips, earlier engine versions and an earlier
metrics version. Do not choose an engine from it.

```bash
python -m benchmarks.run --engine input --condition noisy
python -m benchmarks.run --engine gtcrn --condition noisy
python -m benchmarks.render
```

Read the metrics together. A metric-GAN can raise the perceptual score while it moves the
waveform away from the reference.

<!-- benchmark:denoise:start -->

_**Provisional — full run pending.** Smoke subset only._ Scored with `speechonnxmetrics`; dataset `JacobLinCool/VoiceBank-DEMAND-16k`, rev `4497db342d`, seed 1234, 4 files, 2026-07-23.

**Old result:** a smoke run of 4 files with an older harness. The metrics version is not recorded, and the DNSMOS values are not comparable with current scores.

| Engine | DNSMOS | SIG | SI-SDR | STOI | Spk-sim | RTF | Size | License |
|---|---|---|---|---|---|---|---|---|
| **dpdfnet** — SOTA (measured) | 3.398 | 3.589 | 20.374 | 0.933 | 0.936 | 1.530× | 10.5 MB | Apache-2.0 |
| **gtcrn** | 3.173 | 3.477 | 12.754 | 0.934 | 0.962 | 0.312× | 536 KB | MIT |

Higher is better except columns marked ↓. Non-reference MOS (DNSMOS, SIGMOS) scores the output alone; intrusive columns compare against the clean reference. `Spk-sim` is speaker-embedding cosine — a low value flags an engine that resynthesised a different-sounding voice.

<!-- benchmark:denoise:end -->

The restoration engine `voicefixer` also runs on the `restore` condition (noise, reverb and
band loss together) on VCTK clips:

<!-- benchmark:enhance:start -->

_**Provisional — full run pending.** Smoke subset only._ Scored with `speechonnxmetrics`; dataset `sanchit-gandhi/vctk`, rev `73ef4ee7d4`, seed 1234, 2 files, 2026-07-23.

**Old result:** a smoke run of 2 files with an older harness. The metrics version is not recorded, and the DNSMOS and SigMOS values are not comparable with current scores.

| Engine | DNSMOS | SIGMOS | STOI | MCD↓ | Spk-sim | RTF | Size | License |
|---|---|---|---|---|---|---|---|---|
| **voicefixer** — SOTA (measured) | 2.850 | 2.585 | 0.622 | 10.634 | 0.471 | 2.575× | 415.4 MB | MIT |

Higher is better except columns marked ↓. Non-reference MOS (DNSMOS, SIGMOS) scores the output alone; intrusive columns compare against the clean reference. `Spk-sim` is speaker-embedding cosine — a low value flags an engine that resynthesised a different-sounding voice.

<!-- benchmark:enhance:end -->

## Recommendations

If you only read one line: **use `dpdfnet`**. It needs no optional dependencies, covers
8/16/48 kHz, and scored high in the Provisional tables, which do not decide between engines.

| If you want… | Use | Why |
|---|---|---|
| a sensible default | **dpdfnet** | no extra deps, all three rates |
| the best fullband quality | **mossformer2** | 48 kHz model; keeps content above 8 kHz |
| a metric-GAN with an attention backbone | **mossformergan** | optimises a perceptual metric |
| a small footprint | **gtcrn** | ultra-light, on-device (536 KB on the board) |
| a *spectral* model that predicts phase | **mpsenet** | predicts magnitude and phase in parallel |
| a time-domain model | **metadenoiser** | the only waveform-domain option — fails differently |
| several defects at once | **voicefixer** | restoration, not denoising: noise + reverb + clipping + band loss |
| to reproduce published results | **frcrn**, **cmgan**, **mpsenet (`vb`)** | these are the checkpoints those numbers came from |
| a recording damaged several ways at once | **voicefixer** | restores noise, reverb, clipping and band loss together |
| to keep one speaker that you choose, or to stream | **voiceisolator** | target-speaker extraction, enrolled live or from a clip |
| to keep the main speaker of a 48 kHz recording | **inworld** | for recordings made at 48 kHz; removes noise, music and background voices; no enrollment |
| noise + reverb, SSL-model quality, size no object | **unipase** | generative WavLM enhancement; 16 kHz |

Engines are kept even when something else beats them, so a result can be reproduced or an
architecture compared. `cmgan` stays because a conformer metric-GAN is a distinct thing to
be able to run.

**Licensing is yours to judge.** `metadenoiser` is CC-BY-NC-4.0. Everything else here is MIT
or Apache-2.0. The restriction covers the weights, not audio processed with them.
`audiosronnx list` reports the license of every engine.

## Choosing

**Start with `dpdfnet`.** It is the default, needs no optional dependencies, covers 8, 16
and 48 kHz, and scored high in the Provisional tables, which do not decide between engines.

Then adjust:

- **Fullband source (48 kHz) and quality matters most**: `mossformer2`. Like `dpdfnet`,
  `deepfilternet` and `inworld`, it keeps content above 8 kHz.
- **Footprint is the constraint**: `gtcrn`, or `mpsenet` if you want a full spectral model.
- **Reproducing published benchmarks**: `frcrn`, `cmgan` or `mpsenet` (`vb`).
- **Already depend on `libdf`**: `deepfilternet`.

## dpdfnet

DPDFNet (Ceva), *Dual-Path RNN-based DeepFilterNet*, built on DeepFilterNet2. The whole
enhancement stage is one **stateful** ONNX graph consuming a single STFT frame at a time,
so only a Vorbis-windowed STFT/ISTFT runs outside it, in numpy. It needs no `libdf` wheel,
and is the only engine here with 8 kHz and 16 kHz variants alongside 48 kHz.

Without `model=`, each call chooses a variant from the input rate and the bandwidth of the
clip. The output rate depends only on the input rate.

| Input rate | Content above 9.5 kHz | Variant | Output rate |
|------------|---------------------|---------|-------------|
| 8 kHz or less | - | `dpdfnet2_8khz` | 8 kHz |
| above 8 kHz, up to 16 kHz | - | `dpdfnet2` | 16 kHz |
| above 16 kHz | no | `dpdfnet2`, resampled to 48 kHz | 48 kHz |
| above 16 kHz | yes | `dpdfnet2_48khz` | 48 kHz |

`dpdfnet2_48khz` can remove speech that has no high band, such as a telephone call in a
48 kHz file. On clean 8 kHz speech it can remove 46 dB, which leaves near-silence.

A clip has content above 9.5 kHz when a frequency there is within 66 dB of the spectral
peak. Frequencies below 200 Hz do not set the peak, so rumble and hum below 200 Hz do not hide
the speech.
The level of a frequency is that of its k-th loudest 32 ms frame. k is 5 % of the frame
count, from 1 to 8. The 9.5 kHz limit is 8 kHz plus the slope of a resampler.

- Full-band noise, rounding noise on very quiet speech, or the residue of linear
  interpolation counts as content. Silence also does. The clip then goes to
  `dpdfnet2_48khz`. If speech without a high band loses level there, name `dpdfnet2`.
- Noise with energy above 200 Hz that is 10 dB or more louder than the speech can set the
  peak. Examples are wind, an engine, and hum with harmonics. Full-band speech can then go to
  `dpdfnet2` and lose its high band. Name `model="dpdfnet2_48khz"` for such recordings.
- On very quiet whispered speech, either graph can remove the voice, and `dpdfnet2` often
  removes more. Compare `dpdfnet2` and `dpdfnet2_48khz` on your recording.
- An Opus file made from 16 kHz speech often goes to `dpdfnet2_48khz` too, because the codec
  adds a weak high band. The loss of level is then small (0.1 to 0.2 dB).
- `dpdfnet2` removes everything above 8 kHz. High-band content more than 66 dB below the peak
  is lost, and so is content between 8 and 9.5 kHz when there is none above it.
- The choice is for the whole clip. A clip that has both narrowband and full-band speech goes
  to `dpdfnet2_48khz`.

Do not cut a stream into independent calls. Each call starts the model state again, and the
model removes speech while it settles. On clean 8 kHz speech in a 48 kHz file, `dpdfnet2`
loses 13 dB with 0.5 s chunks and 1 dB with the whole clip. If you must use chunks, make them
long and name a model. Without `model=`, each call chooses again, so the variant can change
between two chunks, for example in a pause. The rate and the length stay correct, but the
sound can change at the join.

One engine keeps each graph that it loads, so calls at different rates do not load a graph
again. Threads can share the engine. Use the rate that `denoise` returns. The
`sample_rate` property gives the rate of the last call, and 48000 before the first call.

The [measured board](#measured-board) scores `dpdfnet` without `model=`, and `dpdfnet2_48khz`
as the row `dpdfnet-48k`. A table marked Provisional scores `dpdfnet2_48khz` in its `dpdfnet` row.

```python
load_denoise("dpdfnet", model="dpdfnet8")        # 16 kHz, highest quality
load_denoise("dpdfnet", model="dpdfnet2_8khz")   # narrowband telephony
load_denoise("dpdfnet", attn_limit_db=12)        # keep a natural noise floor
```

| `model` | Rate | Notes |
|---------|------|-------|
| `dpdfnet2_48khz` | 48 kHz | balanced, fullband |
| `dpdfnet8_48khz` | 48 kHz | highest quality, more compute |
| `baseline` | 16 kHz | fastest, lowest compute |
| `dpdfnet2` / `dpdfnet4` / `dpdfnet8` | 16 kHz | increasing quality |
| `dpdfnet2_8khz` / `dpdfnet8_8khz` | 8 kHz | narrowband |

`attn_limit_db` caps how much the model may attenuate, blending the noisy spectrum back
in. Aggressive gating can sound unnatural on speech pauses; a finite value such as 12
leaves a residual floor.

The adapter is checked against the upstream reference implementation.

## mossformer2

MossFormer2 (Alibaba / ClearerVoice-Studio): a hybrid transformer and recurrent mask
predictor that works at **48 kHz**. The graph predicts a mask from 60 Kaldi mel bins plus
their first and second deltas; that front-end, the mask application and the STFT/ISTFT all
run in numpy.

```python
load_denoise("mossformer2", dither=1.0)   # match upstream's stochastic front-end
```

`dither` defaults to `0` so the engine is deterministic. Upstream uses `1.0`, which moves
the output by a small random amount.

It is checked against the upstream pipeline.

## frcrn

FRCRN (Alibaba / ClearerVoice-Studio): a complex-mask denoiser built from two stacked UNets
with frequency-recurrent layers.

Unlike the others it is not a streaming graph: its `ConvSTFT`/`ConviSTFT` are
Fourier-kernel convolutions, so the whole model is a single waveform-to-waveform graph.
It is checked against the upstream pipeline.

## mpsenet

MP-SENet (Lu et al., same authors as `apbwe`): predicts the **magnitude and phase spectra
in parallel**, rather than masking magnitudes and reusing the noisy phase.

```python
load_denoise("mpsenet")               # dns checkpoint (default)
load_denoise("mpsenet", model="vb")   # VoiceBank+DEMAND checkpoint
```

The two upstream checkpoints are **not** interchangeable: the VoiceBank+DEMAND checkpoint
is trained on one noise set only. Use `vb` only to reproduce the published VoiceBank PESQ
figures.

## gtcrn

GTCRN (Rong et al.): an ultra-light 16 kHz denoiser for on-device use. A single stateful graph
threading three recurrent caches per frame, with the ERB filterbank and subband features
inside the graph.

It denoises less aggressively than dpdfnet. The trade is size, not quality parity; reach
for it when footprint is the binding constraint.

## cmgan

CMGAN (Cao et al.): a conformer-based **metric GAN**. A dense encoder feeds four two-stage
conformer blocks attending along time and frequency in turn; two decoders emit a magnitude
mask plus a complex residual, so it corrects phase rather than reusing the noisy phase. It
is the only conformer engine here.

Being a *metric* GAN it optimises PESQ, and that objective can diverge from waveform
fidelity. Reach for cmgan when you want a conformer metric-GAN specifically, or to
reproduce its published results. Otherwise, start with another engine.

## mossformergan

MossFormerGAN (Alibaba / ClearerVoice-Studio): the MossFormer attention backbone with a
metric-GAN objective. Like `cmgan` it predicts a masked magnitude plus an
additive complex residual, so it corrects phase rather than reusing it.

MossFormer's group attention captures the traced sequence length in a reshape, so the graph
takes a fixed **401-frame** window (~2.5 s) and the adapter slides it with a crossfaded
overlap. The last window ends at the end of the clip, so it is a full window. Upstream's own
decode segments long audio for the same reason.

## voicefixer

VoiceFixer (Liu et al.): general speech **restoration** at 44.1 kHz. Where every other
engine here targets one defect, this is trained to undo noise, reverberation, clipping and
bandwidth loss *together* — reach for it when a recording is damaged in several ways and you
do not want to chain three engines.

Two stages, the same shape as `sidon`: a ResUNet predicts a clean log-mel, and a TFGAN
vocoder resynthesises the waveform. The STFT, the mel projection and the log inverse run in
numpy.

It is **generative**: it resynthesises speech rather than filtering it, so the detail it
restores is invented. Treat the output as enhanced-real — fine to listen to and reasonable
as an acoustic-model target, but not a faithful recovery of what was there. That also means
SNR against a clean reference is the wrong yardstick for it, so the board scores it on the
compound-degradation table above.

It has two graphs, and it works over a fixed 5 s window that the adapter slides. The
last window ends at the end of the clip, rounded up to a whole mel hop of 441 samples, so
that all windows share one frame grid. It is checked against upstream on real speech.

Two things follow upstream or differ from it:

- The STFT magnitude has the floor of upstream, 1e-4. This matters for silence and for the
  empty band of narrowband speech.
- The vocoder is about half of the STFT window late against the input. The adapter drops the
  first 1024 samples of its output. Upstream drops half of the excess length, 882 to 1323
  samples by the clip length. For a clip of 5.000 s it drops 1323, so its output is
  299 samples early against this one. A fixed cut does not change with the length.

A clip shorter than 5 s is padded with zeros, because the graph has a fixed window.
Upstream runs it at its real length, so a short clip matches upstream less well. On one
speech clip, with the two cuts lined up, the SNR against the output of upstream is 25 dB
for a 5 s clip, 9.3 dB for 3 s and 3.2 dB for 2 s. The lag against the input is also a
measurement on one clip: within 45 samples in the bands up to 4 kHz.

## unipase

UniPASE (Rong et al., *IEEE TASLP*): **generative universal speech enhancement**: noise
and reverberation removed in a single feed-forward pass at 16 kHz. Its core is a de-noised
WavLM-Large (`DeWavLM-Omni`) SSL encoder: the L1 and L24 representations are fused by a
Vocos adapter and resynthesised by a Vocos vocoder. The encoder and adapter fuse into one
ONNX graph; the vocoder is a second graph whose Vocos "same"-padding ISTFT runs in numpy
(there is no ONNX `irfft`).

Like `voicefixer` it is **generative**: the detail it restores is invented, not recovered,
so SNR against a clean reference is the wrong yardstick for it. It works over a fixed **8 s window** slid with a 4 s hop and 2 s-trimmed overlap-add,
exactly as upstream's `inference_long.py`.

It has a single fp32 graph for the WavLM encoder and adapter, plus a vocoder graph. It is
checked against the upstream torch pipeline on real speech.

```python
dn = load_denoise("unipase")                    # fp32
dn = load_denoise("unipase", precision="fp16")  # smaller download
```

An **fp16** variant (`precision="fp16"`) gives a smaller download, keeping the conv front-end and every
LayerNorm in fp32 and casting only the heavy weight MatMuls. It is a smaller download, **not**
faster on CPU, because onnxruntime has no native fp16 kernels and up-casts at runtime.
**int8 is not offered.** A per-layer sensitivity sweep
(`conversion/export_unipase.py --sweep`) shows that the 24-layer WavLM-Large loses too much
to dynamic quantization, so no int8 encoder is published. This is the same depth-driven degradation that makes `callenhancer` default to
fp32.

Upstream's optional packet-loss concealment (PLC) and 48 kHz PostNet bandwidth extension
are not shipped — PLC needs a data-dependent CNN-output mask that does not trace, and the
PostNet depends on `espnet2`. Both are candidate follow-ups.

## metadenoiser

Meta's *denoiser* (Defossez et al.): a **causal Demucs** working directly on the waveform —
a convolutional encoder/decoder around an LSTM bottleneck, with no spectral front-end. It
is the only time-domain denoiser here; every other one masks or predicts a spectrum, which
makes it a genuinely different failure mode to have available.

```python
load_denoise("metadenoiser")                  # dns64
load_denoise("metadenoiser", model="dns48")   # smaller model
load_denoise("metadenoiser", model="master64") # same size as dns64, larger training mix
```

**Its weights are CC-BY-NC-4.0**: research and non-commercial use only. That covers the
model, not audio processed with it. Every other denoiser here is MIT or Apache-2.0, so choose
this one deliberately.

The graph divides by the standard deviation of all that it reads. For a clip shorter than the window, the adapter
adds zeros and then a tone at the Nyquist rate that keeps the deviation of the clip. With `dns48`, on clips of 0.5,
1, 3 and 9.9 s, the output is that of upstream except in the last 40 ms. `dns64` and `master64` are not compared with
upstream at the true length of a clip. A clip longer than 10 s is normalised window by window, and upstream normalises
the whole file.

Demucs bakes its padding arithmetic into the trace, so the graphs take a fixed **10 s
window** and the adapter slides that window with a crossfaded overlap. The last window ends
at the end of the clip. The export compares each of the three graphs with torch on windows of 10 s.

## voiceisolator

Scicom's voice isolator (Zolkepli, *The Voice on the Line*, arXiv:2610.35272) keeps **one
speaker** and removes every other voice as well as the noise. Use it when the problem is a
second person, a TV or a meeting room rather than hiss. It is not the Inworld model of the
same name: see [inworld](#inworld).

```python
load_denoise("voiceisolator")                          # enrolls live from the input
load_denoise("voiceisolator", enrollment="caller.wav") # locks onto the voice in a clip
load_denoise("voiceisolator", model="agent")           # adds the presence gate
load_denoise("voiceisolator", quantized=True)          # 8-bit graphs
```

The graphs are the CPU release: a distillation of the large GPU model, a
frame transformer over the last 10 s plus frame and band LSTMs. It is causal, with 10 ms
hops and 10 ms of delay.

**Enrollment** decides whose voice survives. By default the speaker vector comes from the
loudest 3 s of the input heard so far. It is re-made every half second until 15.5 s, then
fixed. Before 3 s the model runs on its learned "no enrollment" vector. An `enrollment`
clip of the speaker alone replaces the live rule.

**The `agent` model** adds a presence head. Where the speaker is not talking, the output is
exact digital silence, so a downstream VAD fires less on other voices. `gate="off"` turns
it off, and a `"THETA:HOLD:THETA_OFF:KEEP_DB"` string sets it by hand.

**Streaming.** `stream()` returns a stream you `push()` 16 kHz audio into, any amount at a
time. Output lags input by 160 samples, and `flush()` returns the tail:

```python
iso = load_denoise("voiceisolator")
s = iso.stream()
for chunk in mic_chunks:          # 16 kHz float32
    play(s.push(chunk))
play(s.flush())
```

The numpy side reproduces upstream's reference runtime bit for bit, for both models in fp32
and int8; the tests check this on 22 s of audio. Upstream's voicebot greeting mode is not included.

**The 555 M model.** The default graphs are the CPU release. The full GPU release
(`Scicom-intl/voice-isolator`, WavLM-Large made causal beside a wider transformer) is
exported to ONNX as well:

```python
load_denoise("voiceisolator", model="large")
load_denoise("voiceisolator", model="large-agent")   # with the gate
```

Its step graph takes a fixed block of frames, so a stream emits output in blocks. It is
slower than realtime on CPU, because it was built for a GPU. Both models are checked against
upstream's PyTorch streaming step, with and without the gate, past the point where the
10 s attention rings wrap.

Two cautions. On broadband noise alone, use a denoiser such as `dpdfnet`, because removing
voices is its job. On a 0 dB mix of a fullband voice and a telephone-band
voice, it kept the fullband voice even when enrolled on the telephone-band one. The
enrollment still moved the result toward the enrolled voice.

**License:** the upstream model cards declare Apache-2.0. The graphs download from
`OpenVoiceOS-Model-Exports/voiceisolator`.

## inworld

Inworld's Voice Isolator v1 (the offline model, 64 M parameters) keeps the **main speaker**
of a 48 kHz recording. It removes noise, music and background voices, and it reduces late
reverberation. The network splits the spectrum into bands. Attention along time and Mamba
scans along time and across bands then predict a correction that is added to the input.

```python
load_denoise("inworld")
```

`inworld` and [`voiceisolator`](#voiceisolator) are different models from different authors:

| | `inworld` | `voiceisolator` |
|---|---|---|
| Upstream | Inworld AI, *Voice Isolator v1* | Scicom, *voice-isolator* |
| Rate | 48 kHz | 16 kHz |
| Speaker it keeps | the main speaker of the recording | the enrolled speaker |
| Streaming | no: it reads 8 s windows | yes, with 10 ms of delay |
| License | Apache-2.0 | Apache-2.0 |

A clip of 8 s or less is a single pass. A longer clip runs in 8 s windows with 2 s linear
crossfades, and the last window ends at the end of the clip, as upstream does. The STFT and
the windows run in numpy.

**Cost.** The engine is many times slower than realtime on a CPU. One 8 s window takes about
210 CPU seconds, and a longer recording runs one window for every 6 s: about 35 CPU seconds
for each second of audio. A full window needs about 3 GB of memory. Use `dpdfnet` when noise is
the only problem.

**Give it 48 kHz recordings.** The model is built for them. The engine resamples a recording
at a lower rate, but the band above that recording stays empty, and the model can then remove
clean speech. The upstream code does the same. On four clean clips of 3 s, `speech8k.wav`
and `two_voices.flac` from 1 s to 4 s stay almost unchanged. `two_voices.flac` from 7 s to
10 s loses 3 dB at 2-4 kHz and 7 dB at 4-7 kHz. `speech16k.wav` loses 9 dB and 14 dB there, and
its correlation with the input is only 0.54.

The loss is not predictable from the rate. For a recording at 8 or 16 kHz, use `dpdfnet`
against noise: on the same clips its correlation is 0.998 or more. Use `voiceisolator`
against other voices.

The graph is a third-party export of the upstream weights and downloads from
`Younicorn/voice-isolator-ONNX`. `conversion/check_inworld.py` compares the engine with the
upstream PyTorch pipeline, and the tests compare it with the golden renders that upstream
publishes. Upstream's realtime model and Voice Isolator v1.5 are not included.

## deepfilternet

DeepFilterNet3 (Schröter et al.): an ERB-band gain mask, and *deep filtering* — a short
complex FIR filter per low-frequency bin of the noisy spectrum across neighbouring frames,
recovering detail a real-valued mask cannot. The filter gives the low 96 bins and the mask
gives the bins above them.

The output is 48 kHz audio that is aligned with the input and has the same duration.

It runs as three ONNX graphs, and its STFT/ERB analysis and synthesis come from the `libdf`
Rust wheel:

```bash
pip install 'audiosronnx[deepfilternet]'
```

```python
load_denoise("deepfilternet", mask_only=True)   # skip deep filtering
```

## Chaining with bandwidth extension

Denoise **before** upscaling. A bandwidth extender asked to work from noisy input will
reconstruct a high band from the noise:

```python
clean, rate = load_denoise("dpdfnet").denoise("noisy_8k.wav")
wide, _ = load_sr("lavasr").upscale(clean, rate)
```

The restoration engines (`sidon`, `callenhancer`) already denoise as part of resynthesis,
so they do not need a separate denoise pass.

---

[← Prev](index.md) · [Home](index.md) · [Next →](separation.md)
