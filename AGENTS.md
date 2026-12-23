# AGENTS.md
<!-- agent-hint
covers: purpose, repo map, setup and test commands, enforced rules
source: pyproject.toml, audiosronnx/, benchmarks/, test/
generated: no
verify: test -f audiosronnx/audio.py && test -f audiosronnx/api.py && test -f benchmarks/render.py && test -d conversion
see: docs/index.md
-->

audiosronnx removes noise from speech and extends narrowband speech to 48 kHz. All inference runs on ONNX Runtime, with numpy and scipy for the signal processing.

## Repo map

| Path | Contents |
| :--- | :--- |
| `audiosronnx/api.py` | `load_sr`, `load_denoise`, `load_separate`, `available_models`, `available_denoisers`, `available_separators` |
| `audiosronnx/base.py` | The `SRModel`, `Denoiser` and `Separator` contracts, `EngineEntry`, `ENGINE_REGISTRY`, `register_engine` |
| `audiosronnx/separation.py` | Permutation alignment and `main_voice` |
| `audiosronnx/mute.py` | `mute_other_voices`: silence where only another voice talks |
| `audiosronnx/audio.py` | Audio input: paths, `int16` bytes, numpy arrays, resampling |
| `audiosronnx/engines/` | One adapter for each engine |
| `audiosronnx/cli.py` | The `audiosronnx` command |
| `benchmarks/` | The board: `run.py` scores engines, `render.py` writes the docs tables |
| `conversion/` | Maintainer scripts that export the ONNX graphs (need the `convert` extra) |
| `test/` | Unit tests and end-to-end tests of the engines |
| `docs/` | User docs; start at `docs/index.md` |

## Setup and tests

```bash
uv venv && uv pip install -e ".[test]"
.venv/bin/python -m pytest -q test/
```

The default suite downloads weights for the end-to-end engine tests. An engine test skips only when the Hub cannot be reached; every other load error fails it. Under `CI`, the CallEnhancer tests use the int8 feature extractor. The default suite skips the `benchmark` marker. `pytest -m benchmark` downloads weights and gold audio, so run it only when CI cannot answer the question.

## Rules

- No torch at runtime. Torch is only in the `convert` extra.
- An engine ships only when it exports to a single static ONNX graph, runs on CPU, and matches the upstream pipeline end to end. `docs/not-shipped.md` records each refused model.
- Keep an engine even when another engine scores higher, so published results stay reproducible.
- Measured tables in the docs come only from `benchmarks/results/published/<condition>/<engine>.jsonl`, through `benchmarks/render.py`. Do not edit the text between the `benchmark:` markers by hand.
- Pin every Hugging Face download by revision.
