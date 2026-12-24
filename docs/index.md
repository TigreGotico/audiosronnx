# audiosronnx documentation
<!-- agent-hint
covers: the reading order of the docs, the two jobs, one example with its output
source: audiosronnx/api.py, test/resources/speech8k.wav
generated: no
verify: cd .. && awk '/^```python/{f=1;next}/^```/{f=0}f' docs/index.md | python3 - | diff - <(awk '/^```text/{f=1;next}/^```/{f=0}f' docs/index.md)
see: ../README.md
-->

audiosronnx removes noise from speech and extends narrowband speech to 48 kHz, with ONNX Runtime and no torch.

The library does three jobs, with three entry points:

- **Denoising** (`load_denoise`) removes background noise and keeps the engine's sample rate. Use it when the band is good but the recording has noise.
- **Bandwidth extension** (`load_sr`) adds high-frequency content that is not in the input, and always gives 48 kHz. Use it on narrowband sources: 8 kHz telephony, 16 kHz recordings, low-fidelity TTS.
- **Separation** (`load_separate`) splits a mixture of voices into one signal for each voice. See [separation.md](separation.md).

Denoise first, then extend. If you extend first, the extender builds a high band from the noise.

```python
from audiosronnx import load_denoise, load_sr

clean, rate = load_denoise("dpdfnet").denoise("test/resources/speech8k.wav")
wide, wide_rate = load_sr("lavasr").upscale(clean, rate)
print(rate, wide_rate, wide.shape)
```

```text
8000 48000 (144000,)
```

[`examples/denoise_then_upscale.py`](../examples/denoise_then_upscale.py) is the same pipeline as a script.

## Pages

| Page | Contents |
| :--- | :--- |
| [denoising.md](denoising.md) | Every denoise engine, the measured board, and how to choose one |
| [separation.md](separation.md) | Splitting voices apart (`load_separate`), picking the main voice, muting the other voices |
| [engines.md](engines.md) | Every bandwidth-extension engine: architecture, rates, size, options, precision |
| [api.md](api.md) | `load_sr`, `load_denoise`, `load_separate`, the `SRModel`, `Denoiser` and `Separator` contracts, the registry |
| [cli.md](cli.md) | Command-line reference |
| [custom-engines.md](custom-engines.md) | Register your own engine |
| [conversion.md](conversion.md) | How the ONNX graphs are made and checked |
| [not-shipped.md](not-shipped.md) | Models that were checked and refused, with the reasons |
| [benchmark.md](benchmark.md) | The measured board: conditions, clip sets, metrics and commands |
