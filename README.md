# audiosronnx
<!-- agent-hint
covers: what audiosronnx does, how to install it, one example with its output, the engine choice in short, the docs map
source: pyproject.toml, audiosronnx/__init__.py, audiosronnx/api.py, audiosronnx/cli.py, test/resources/speech8k.wav
generated: no
verify: awk '/^```python/{f=1;next}/^```/{f=0}f' README.md | python3 - | diff - <(awk '/^```text/{f=1;next}/^```/{f=0}f' README.md)
see: docs/index.md
-->

audiosronnx cleans and widens speech audio. It removes background noise, and it extends narrowband speech (8 kHz telephony, muffled recordings, low-fidelity TTS) to a 48 kHz signal. All inference runs on [ONNX Runtime](https://onnxruntime.ai/). There is no torch at runtime: every STFT, filterbank and resampler is numpy or scipy code.

```bash
pip install audiosronnx
```

Denoise first, then extend the band. The example reads a 3 s clip at 8 kHz from the repository:

```python
from audiosronnx import load_denoise, load_sr

clean, rate = load_denoise("dpdfnet").denoise("test/resources/speech8k.wav")
print(clean.dtype, rate, round(len(clean) / rate, 2))
wide, wide_rate = load_sr("lavasr").upscale(clean, rate)
print(wide.dtype, wide_rate, round(len(wide) / wide_rate, 2))
```

```text
float32 8000 3.0
float32 48000 3.0
```

A denoiser returns audio at the engine's own rate (`dpdfnet` chooses 8, 16 or 48 kHz from the input rate). A bandwidth extender always returns 48 kHz. The same jobs run from the command line:

```bash
audiosronnx denoise noisy.wav clean.wav
audiosronnx upscale clean.wav wide_48k.wav
audiosronnx list
```

Runtime dependencies are `numpy`, `onnxruntime`, `scipy`, `soundfile` and `huggingface_hub`. Weights download on first use to `~/.local/share/audiosronnx` (or `$XDG_DATA_HOME/audiosronnx`), pinned by revision.

## Two jobs

| Job | Entry point | Output rate | Default engine |
| :--- | :--- | :--- | :--- |
| Denoising: remove background noise | `load_denoise()`, `audiosronnx denoise` | The engine's rate | `dpdfnet` |
| Bandwidth extension: add the missing high band | `load_sr()`, `audiosronnx upscale` | 48 kHz | `lavasr` |

`load_denoise()` refuses a bandwidth-extension engine. Do the jobs in this order: denoise, then extend. If you extend first, the extender builds a high band from the noise.

## Which engine

| Problem | Engine |
| :--- | :--- |
| Background noise | `dpdfnet` |
| Narrowband or muffled, but clean | `lavasr` |
| Noisy and narrowband | `dpdfnet`, then `lavasr` |
| Telephony with codec damage | `callenhancer` (restoration) |
| Damage of several types at once | `voicefixer` (restoration) |
| Other voices over the speaker | `voiceisolator` (16 kHz, keeps the enrolled speaker), `inworld` (48 kHz recordings, keeps the main speaker) |
| Two talkers in one recording | `mossformer2ss` (separation, `load_separate`) |
| Another voice between the sentences of the speaker | `mute_other_voices` (diarization, no engine) |
| Small footprint | `gtcrn` (denoise), `novasr` (extend) |

`sidon`, `callenhancer`, `flowhigh`, `voicefixer` and `unipase` are generative. They make the speech again instead of filtering it, so the detail they add is invented, not recovered.

The weights of `callenhancer` and `metadenoiser` (all its variants, `master64` included) are CC-BY-NC-4.0, and `voiceisolator` declares "other" upstream. All other weights are MIT or Apache-2.0. `audiosronnx list` shows the licence of each engine.

## Documentation

Start at [docs/index.md](docs/index.md).

| Page | Contents |
| :--- | :--- |
| [docs/denoising.md](docs/denoising.md) | Every denoiser, the measured board, and how to choose |
| [docs/separation.md](docs/separation.md) | `load_separate`, source order, the main-voice pick, `mute_other_voices` |
| [docs/engines.md](docs/engines.md) | Every bandwidth-extension engine, the measured board, precision |
| [docs/api.md](docs/api.md) | `load_sr`, `load_denoise`, the model contracts, the registry |
| [docs/cli.md](docs/cli.md) | Command-line reference |
| [docs/custom-engines.md](docs/custom-engines.md) | Register your own engine |
| [docs/conversion.md](docs/conversion.md) | How the ONNX graphs are made and checked |
| [docs/not-shipped.md](docs/not-shipped.md) | Models that were checked and refused, with the reasons |

Runnable scripts are in [examples/](examples).

## License

Apache-2.0. Model weights keep their upstream licences.
