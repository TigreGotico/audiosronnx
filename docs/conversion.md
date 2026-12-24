# Conversion
<!-- agent-hint
covers: how the ONNX graphs are made and checked against upstream
source: conversion/
generated: no
verify: test -d conversion
see: docs/index.md
-->

Weights are exported from the upstream PyTorch releases, validated, and published to the
Hugging Face Hub pinned by revision. The scripts live in [`../conversion/`](../conversion)
and need the `convert` extra:

```bash
pip install 'audiosronnx[convert]'
python conversion/export_sidon.py --output-dir ./out/sidon
```

They are maintainer tools. Nothing in `conversion/` is imported at runtime, and torch is
never a runtime dependency.

## Hosted weights

| Repository | Files |
|------------|-------|
| `OpenVoiceOS-Model-Exports/lavasr` | `backbone.onnx`, `spec_head.onnx`, `denoiser_core.onnx` |
| `OpenVoiceOS-Model-Exports/novasr` | `novasr.onnx` |
| `OpenVoiceOS-Model-Exports/hifiganbwe` | `hifiganbwe_wavenet.onnx` |
| `OpenVoiceOS-Model-Exports/apbwe` | `apbwe.onnx` |
| `OpenVoiceOS-Model-Exports/sidon` | `feature_extractor.int8.onnx`, `decoder.onnx` |
| `OpenVoiceOS-Model-Exports/unipase` | `encoder_adapter.onnx`, `vocoder.onnx`, `encoder_adapter.fp16.onnx`, `vocoder.fp16.onnx` |
| `OpenVoiceOS-Model-Exports/callenhancer` | `feature_extractor.onnx` (+ `.data`), `feature_extractor.int8.onnx`, `decoder.onnx` |
| `OpenVoiceOS-Model-Exports/deepfilternet` | `enc.onnx`, `erb_dec.onnx`, `df_dec.onnx` |
| `OpenVoiceOS-Model-Exports/dpdfnet` | 8 variants across 8 / 16 / 48 kHz |
| `OpenVoiceOS-Model-Exports/gtcrn` | `gtcrn_simple.onnx` |
| `OpenVoiceOS-Model-Exports/frcrn` | `frcrn.onnx` |
| `OpenVoiceOS-Model-Exports/mossformer2` | `mossformer2_48k.onnx` |
| `OpenVoiceOS-Model-Exports/mossformer2-ss-onnx` | `mossformer2_ss_16k.onnx` |
| `OpenVoiceOS-Model-Exports/metadenoiser` | `dns64.onnx`, `dns48.onnx`, `master64.onnx` |
| `OpenVoiceOS-Model-Exports/mpsenet` | `mpsenet_dns.onnx`, `mpsenet.onnx` |
| `OpenVoiceOS-Model-Exports/voiceisolator` | `step.onnx`, `enroll.onnx`, `config.json` per model: CPU `/`, `int8/`, `agent/`, `agent/int8/`; 555 M `large/`, `large/agent/` (+ `step.onnx.data`) |
| `Younicorn/voice-isolator-ONNX` (third party) | `onnx/model.onnx`, the `inworld` engine |

The voice isolator's CPU folders are the upstream graphs unchanged. The `large/` folders
come from:

```bash
python conversion/export_voiceisolator.py --out ./out/large
python conversion/export_voiceisolator.py --sub agent --out ./out/large/agent
```

Each export writes `step.onnx` with its weights in `step.onnx.data`, `enroll.onnx`
and `config.json`. `load_denoise("voiceisolator", model_dir=...)` loads a local export.
`conversion/check_voiceisolator.py <dir> <speech.wav>` compares an export with upstream's
PyTorch streaming step on 14 s of audio, past the point where its 10 s rings wrap.

The `inworld` graph is a third-party export of `inworld/voice-isolator`. This check runs the
upstream package and the engine on the same recordings, and fails when they differ. The
SI-SDR limit is 70 dB. A recording below 48 kHz has an empty high band, where the network
reads rounding noise. For such a recording, the script also measures the floor: the SI-SDR
of upstream against itself when its input moves by a rounding. The limit is then the smaller
of 70 dB and the floor minus 3 dB. The check needs `inworld-voice-isolation` and about 4 GB
of memory:

```bash
python conversion/check_inworld.py test/resources/speech16k.wav recording_longer_than_8s.wav
```

`conversion/export_mpsenet.py` makes the two `mpsenet` graphs from the upstream checkpoints at
a pinned commit. `conversion/_engine_gate.py` compares the graph with the upstream torch module on inputs
shorter and longer than the traced length, and compares the engine output with torch and with
the pinned graph. The limit is the one above.

The `Export ONNX` workflow (`.github/workflows/export.yml`) runs `export_metadenoiser.py --models master64` or `export_mossformer2ss.py` on a CPU runner. It installs torch 2.9.1 and the upstream package in the job only, and attaches the graph as an artifact. It uploads nothing to the Hub.

Each script fails the job when a graph does not match torch. The gate is the maximum error relative to the peak of the torch output (at most 1e-3) and the SI-SDR of the ONNX output against torch (at least 70 dB). The fp32 noise floor, measured as torch fp32 against torch fp64 on the same inputs, is 84 dB or more; the GroupNorm defect below measures 48 to 62 dB.

## Validation

A graph is not accepted on a successful export. Each is checked two ways:

1. **Per-graph parity** against the PyTorch module on identical input.
2. **End-to-end parity** against the *upstream inference pipeline*, including whatever
   normalisation, padding and windowing that pipeline applies outside the model.

The second matters more than the first. Reproducing a model but not its surrounding
pipeline yields audio that sounds plausible and is quietly wrong.

`conversion/` holds the export script of each engine. The script checks the graph against
the upstream pipeline.

## Export hazards

Four failure modes that a naive parity check passes.

### Constant folding bakes in the traced length

`do_constant_folding=True` can specialise a graph to the sequence length it was traced at.
MossFormer2 exported this way agrees with PyTorch **at the traced length** and is badly
wrong at other lengths.

Export attention models with `do_constant_folding=False`, and sweep several lengths against
the PyTorch module afterwards. Fully-convolutional graphs are immune; `frcrn` was verified
length-independent with folding enabled.

### `nn.MultiheadAttention` specialises the sequence length

Stock `torch.nn.MultiheadAttention` bakes its reshapes to the traced length under both the
TorchScript and dynamo exporters. The resulting graph raises a `Reshape` shape mismatch at
any other length — loud rather than silent, but still fatal.

The fix is a drop-in attention module that reuses the same `in_proj_weight` / `out_proj`
weights and writes every reshape with `-1`. MP-SENet's published graph was exported that
way. `conversion/_free_attention.py` holds the module, and `conversion/export_mpsenet.py`
uses it.

### GroupNorm over a long sequence loses fp32 precision

`nn.GroupNorm(1, C)` on a `[B, C, L]` tensor reduces all `C * L` values at once. MossFormer2 applies it to the 512 x 3999 encoder output. In ONNX Runtime that norm alone drops the graph to 65 dB SI-SDR against torch, and the separated output to 48-62 dB. A correlation check still reads 0.9999999.

`export_mossformer2ss.py` exports the same function as `StableGroupNorm`: it reduces over time, then over channels, and subtracts the mean before it computes the variance. The ONNX output is then at the fp32 noise floor (82-116 dB).

### The pipeline outside the graph

Upstream code routinely normalises, pads or scales around the model, and the model is often
sensitive to it:

- **FRCRN** applies a two-stage RMS normalisation to −25 dBFS and an idiosyncratic padding
  rule. Without them, the output still sounds like speech but is far from the upstream
  output.
- **MossFormer2** scales the waveform by 32768 before its filterbank; log-mel is not
  scale-invariant.
- **DPDFNet** seeds its recurrent state from values embedded in the ONNX metadata. Starting
  from zeros audibly corrupts the first second.

The reliable way to find these is to instrument the upstream pipeline — wrap the model's
`forward` to capture exactly what tensor it receives — rather than reading the code and
inferring.

## Checkpoints are not interchangeable

Where a project publishes several checkpoints, they can differ more than the architecture
does. MP-SENet publishes a DNS Challenge checkpoint and a VoiceBank+DEMAND checkpoint, and
`dns` is the default.

Measure each checkpoint rather than taking the one the paper's headline number was reported
on.

---

[← Prev](custom-engines.md) · [Home](index.md) · [Next →](not-shipped.md)
