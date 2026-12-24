# Speech separation
<!-- agent-hint
covers: the separation engine, the Separator contract, the main-voice pick, muting the other voices
source: audiosronnx/engines/mossformer2ss.py, audiosronnx/separation.py, audiosronnx/mute.py, audiosronnx/base.py
generated: no
verify: test -f audiosronnx/separation.py && grep -q "def main_voice" audiosronnx/separation.py && grep -q "def mute_other_voices" audiosronnx/mute.py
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

The engine downloads `mossformer2_ss_16k.onnx` from `OpenVoiceOS-Model-Exports/mossformer2-ss-onnx` at a pinned revision. To use a local export, pass `onnx_path`: `load_separate("mossformer2ss", onnx_path="mossformer2_ss_16k.onnx")`.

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

## Mute the other voices

`mute_other_voices` sets the audio to silence where only another voice talks. It does not split voices that talk at the same time, and it changes no other sample. A speaker diarizer finds who talks when.

```python
from audiosronnx import mute_other_voices
from audiosronnx.audio import read_wav

audio, rate = read_wav("dictation.wav")
muted, intervals = mute_other_voices(audio, rate)
print(intervals)                       # [(start, end), ...] in seconds
```

The function returns a copy of the audio and the muted intervals. The copy has the rate, the dtype and the shape of the input. The input is an array `[samples]` or `[samples, channels]`.

The rules apply in this order:

| Step | Rule | Argument | Default |
| :--- | :--- | :--- | ---: |
| 1 | The main speaker is the voice with the most frames at this activity or more | `main_threshold` | 0.5 |
| 2 | A frame is a candidate when the main speaker is under `main_threshold` and another voice is at this activity or more | `other_threshold` | 0.3 |
| 3 | Pieces with a gap under this length are joined | `join_gap` | 0.3 s |
| 4 | Pieces under this length are dropped | `min_piece` | 0.5 s |
| 5 | Each piece loses this length at each end | `trim` | 0.1 s |

When no voice reaches `main_threshold`, there is no main speaker, and nothing is muted.

The defaults are the parameters of arm B of an internal study of dictation audio (S107). That arm ran Sortformer v2.1 in NeMo. The ONNX export here is Sortformer v2, so results of the study do not apply to this function.

The diarizer can give speech of the main speaker to another voice. The function then mutes speech that you want to keep. Compare the intervals with the recording before you use the output, and keep the original audio.

The default diarizer is `speakeronnx.load_diarizer()`: NVIDIA `diar_streaming_sortformer_4spk-v2`, at most 4 voices, licence CC-BY-4.0. It needs the `speaker` extra, and it downloads an ONNX file of 492 MB at a pinned revision. The extra needs Python 3.11 or later. To use another diarizer, pass an object with `activity(array, sample_rate=...)` that returns the probabilities `[frames, voices]` and the length of a frame in seconds.

The test clip `test/resources/two_voices.flac` joins three LibriSpeech utterances (CC-BY-4.0, [openslr.org/12](https://www.openslr.org/12)): 1272-128104-0000, 2277-149896-0002 and 1272-128104-0001. The second speaker talks from 5.86 s to 10.69 s.

## Measured board

The board scores separation on two VCTK speakers at equal power, the `sep0db` condition of
[benchmark.md](benchmark.md).

```bash
python -m benchmarks.run --engine input --condition sep0db
python -m benchmarks.run --engine mossformer2ss --condition sep0db
python -m benchmarks.render
```

<!-- benchmark:separate:start -->

No result is published.

<!-- benchmark:separate:end -->

## Export

`conversion/export_mossformer2ss.py` writes `mossformer2_ss_16k.onnx` with the input `mix[1, 32000]` and the output `sources[1, 2, 32000]`. It compares PyTorch and ONNX Runtime on full and zero-padded windows, and fails when the error is above 1e-3 of the peak or the SI-SDR is below 70 dB ([conversion](conversion.md#groupnorm-over-a-long-sequence-loses-fp32-precision)). The `Export ONNX` workflow runs the script on a CPU runner and attaches the graph as an artifact.

---

[← Prev](denoising.md) · [Home](index.md) · [Next →](engines.md)
