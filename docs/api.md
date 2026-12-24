# API reference
<!-- agent-hint
covers: the public API: load_sr, load_denoise, the model contracts, the registry
source: audiosronnx/__init__.py, audiosronnx/api.py, audiosronnx/base.py
generated: no
verify: python3 -c "import audiosronnx as a;t=open('docs/api.md').read();m=[n for n in a.__all__ if n!='__version__' and n not in t];print(m);assert not m"
see: docs/index.md
-->

Two entry points, one per job. Both return an object with array, file and directory
methods; the array form is the primitive and the others are built on it.

## Bandwidth extension

```python
load_sr(engine="lavasr", *, providers=None, cache_dir=None, revision=None, **engine_kwargs) -> SRModel
```

| Argument | Meaning |
|----------|---------|
| `engine` | registry alias — see [engines.md](engines.md) |
| `providers` | onnxruntime execution providers (default `["CPUExecutionProvider"]`) |
| `cache_dir` | override the model download cache |
| `revision` | pin a different HuggingFace revision |
| `**engine_kwargs` | forwarded to the adapter, e.g. `denoise=True`, `precision="int8"`, or `num_threads=2` (see [Threads](#threads)) |

A keyword that the engine does not take raises `TypeError`. A custom engine that takes its
own keywords names them in `__init__` and passes no other keyword to the base class.

A loader raises `ValueError` for an engine of another kind, and the message names the
loader for that engine. An unknown alias raises `KeyError`.

### `SRModel`

| Method | Returns |
|--------|---------|
| `upscale(audio, sample_rate=None)` | `(np.ndarray float32 mono, 48000)` |
| `upscale_file(in_path, out_path)` | `out_path` |
| `upscale_dir(in_dir, out_dir, *, pattern=None)` | list of written paths |
| `sample_rate` | output rate (always 48000, the constant `OUTPUT_SAMPLE_RATE`) |

`audio` is a path, WAV bytes, raw `int16` PCM bytes, or a numpy array. `sample_rate` is
required for arrays and raw PCM bytes, and ignored for paths and WAV bytes.

## Denoising

```python
load_denoise(engine="dpdfnet", *, providers=None, cache_dir=None, revision=None, **engine_kwargs) -> Denoiser
```

Same arguments. Passing a bandwidth-extension alias raises `ValueError`.

### `Denoiser`

| Method | Returns |
|--------|---------|
| `denoise(audio, sample_rate=None)` | `(np.ndarray float32 mono, rate)` |
| `denoise_file(in_path, out_path)` | `out_path` |
| `denoise_dir(in_dir, out_dir, *, pattern=None)` | list of written paths |
| `sample_rate` | the engine's native rate. For `dpdfnet` without `model=`, the rate of the last call |

A denoiser returns audio at **its own native rate**, not the input rate. Input at another
rate is resampled in. Check the returned rate rather than assuming it round-trips:

```python
clean, rate = load_denoise("gtcrn").denoise("input_48k.wav")   # rate == 16000
```

`dpdfnet` without `model=` chooses its variant for each call. See
[denoising.md](denoising.md#dpdfnet).

## Separation

```python
load_separate(engine="mossformer2ss", *, providers=None, cache_dir=None, revision=None, **engine_kwargs) -> Separator
main_voice(sources, rate, enrollment=None, embedder="titanet-large") -> np.ndarray
mute_other_voices(audio, rate, diarizer=None, *, main_threshold=0.5, other_threshold=0.3,
                  join_gap=0.3, min_piece=0.5, trim=0.1) -> (np.ndarray, [(start, end), ...])
```

| `Separator` member | Returns |
|--------------------|---------|
| `separate(audio, sample_rate=None)` | `(list of np.ndarray float32 mono, rate)` |
| `sample_rate` | the engine's native rate |

See [separation.md](separation.md).

## Threads

`num_threads` sets the intra-op thread count of each ONNX Runtime session of the engine.
Every built-in engine takes it. A custom engine that does not name it raises `TypeError`.
The default is `None`, and each engine then uses this count:

| Engine | Threads by default |
|--------|--------------------|
| `deepfilternet` | ONNX Runtime selects the count |
| `voiceisolator`, `release` and `agent` models | 1 |
| `voiceisolator`, `large` and `large-agent` models | the CPU count |
| all other engines | the CPU count |

A value less than 1 raises `ValueError`.

An engine loads its sessions at the first call, and `deepfilternet` loads them in the
constructor. Threads that share one engine load each session one time.

## Registry

```python
available_models()      # every engine alias
available_denoisers()   # denoise/enhance aliases only
available_separators()  # separation aliases only
get_engine(alias)       # -> EngineEntry
register_engine(entry)  # add your own
ENGINE_REGISTRY         # dict of alias -> EngineEntry
```

`EngineEntry` carries `alias`, `adapter_class`, `description`, `input_sample_rate`,
`output_sample_rate`, `license`, `extras`, and `kind` (`"sr"`, `"denoise"`, `"enhance"` or `"separate"`).
`rate_note` is optional: `audiosronnx list` prints it in place of the two rates.
`kind` is what `load_sr`, `load_denoise` and `load_separate` filter on.

## Behaviour worth knowing

- **Output is always mono float32.** Stereo input is averaged down.
- **Empty input returns empty output**, not an error.
- **Length is preserved** by denoisers, and scaled by `48000/input_rate` by SR engines.
- **Silent input yields finite output.** Engines that normalise by RMS or peak
  short-circuit rather than dividing by zero.
- **A NaN or infinite sample raises `ValueError`**, in an array or in a file. A file that
  is absent or that cannot be decoded also raises `ValueError`.
- **`audiosronnx.audio.write_wav` takes float audio.** It rounds to 16-bit PCM and clips
  to [-1, 1]. An integer array raises `TypeError`, and a NaN or infinite sample raises
  `ValueError`.
- **Models download on first use** to `~/.local/share/audiosronnx` (or `$XDG_DATA_HOME`),
  pinned by revision.
- **A repo folder in that cache can be a symlink** to another place, for example on another
  disk. `huggingface_hub` 1.32.0 and later keeps files in a shared store, `hf/blobs`, and can
  then leave a link that does not resolve. The package puts a copy of the file that you load
  in its place, so that file takes disk space twice.
- **Sessions are created lazily**, on the first call rather than at construction.

---

[← Prev](engines.md) · [Home](index.md) · [Next →](cli.md)
