# Speech separation
<!-- agent-hint
covers: the separation engine, the Separator contract, the main-voice pick
source: audiosronnx/engines/mossformer2ss.py, audiosronnx/separation.py, audiosronnx/base.py
generated: no
verify: test -f audiosronnx/separation.py && grep -q "def main_voice" audiosronnx/separation.py
see: docs/index.md
-->

A separation engine splits a recording of several voices into one signal for each voice. Use `load_separate` for it. Denoising keeps all speech; separation keeps each speaker apart.

| Engine | Rate | Speakers | License | Notes |
| :--- | :--- | :--- | :--- | :--- |
| mossformer2ss | 16 kHz | 2 | Apache-2.0 | ClearerVoice-Studio `MossFormer2_SS_16K` |

## Use

```python
from audiosronnx import load_separate

sep = load_separate("mossformer2ss")
sources, rate = sep.separate("two_talkers.wav")    # list of two float32 arrays, 16000
```

`separate(audio, sample_rate=None)` accepts the same inputs as `denoise`. It returns the sources at the engine rate (16 kHz). Input at another rate is resampled. The sources have the length of the resampled input. Empty input gives empty sources.

The graph is not uploaded yet. Until the upload, a download is refused with an error that names the options. Export the graph with `conversion/export_mossformer2ss.py` and load it with `load_separate("mossformer2ss", onnx_path="mossformer2_ss_16k.onnx")`.

## Windows and source order

The network takes a fixed 2 s window (32000 samples), because a graph exported with a dynamic length does not match PyTorch above the length it was traced at. The engine slides the window with a 0.5 s crossfaded overlap.

The network does not keep a voice in the same output slot from one window to the next. Before a window joins the output, the engine compares its sources with the output so far over the overlap. It picks the order with the highest sum of correlations. A silent overlap keeps the order, whether that order is right or not. The alignment is best effort: each output signal follows one voice while the overlaps carry speech that tells the voices apart.

As upstream does, the engine peak-normalises the input before the network. It scales each source to the RMS of the input.

## Main voice

`main_voice` picks one source from a list.

```python
from audiosronnx import main_voice

voice = main_voice(sources, rate)                          # most voiced energy
voice = main_voice(sources, rate, enrollment="me.wav")     # closest to the enrolled speaker
```

Without an enrollment clip, the pick is the source with the most voiced energy. A 20 ms frame is voiced when its RMS is within 20 dB of the loudest frame of any source. No model runs.

With an enrollment clip (a path, or an array at `rate`), the pick is the source whose speaker vector has the highest cosine to the vector of the clip. `embedder` is a `speakeronnx` model alias. The default is `titanet-large`. An object with `embed(array, sample_rate=...)` and a `sample_rate` attribute also works. The function resamples each signal to that rate and passes the rate with it. The vector path needs the `speaker` extra:

```bash
pip install 'audiosronnx[speaker]'
```

Without the extra, the call raises `ImportError` with this command.

The engine has the same option. With `main_voice=True`, `separate` returns one array instead of a list:

```python
sep = load_separate("mossformer2ss", main_voice=True, enrollment="me.wav")
voice, rate = sep.separate("two_talkers.wav")
```

## Export

`conversion/export_mossformer2ss.py` writes `mossformer2_ss_16k.onnx` with the input `mix[1, 32000]` and the output `sources[1, 2, 32000]`. It compares PyTorch and ONNX Runtime on full and zero-padded windows, and fails when the error is above 1e-3 of the peak or the SI-SDR is below 70 dB ([conversion](conversion.md#groupnorm-over-a-long-sequence-loses-fp32-precision)). The `Export ONNX` workflow runs the script on a CPU runner and attaches the graph as an artifact.

---

[← Prev](denoising.md) · [Home](index.md) · [Next →](engines.md)
