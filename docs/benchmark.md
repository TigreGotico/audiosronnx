# Benchmark
<!-- agent-hint
covers: the conditions, clip sets, metrics and commands of the measured board
source: benchmarks/
generated: no
verify: python3 -c "from benchmarks import mix;t=open('docs/benchmark.md').read();m=[c for c in mix.CONDITIONS if '`'+c+'`' not in t];print(m);assert not m"
see: docs/index.md
-->

The benchmark scores one engine under one condition on fixed clips, with `speechonnxmetrics`.
The engine `input` returns the audio as it gets it. It is the baseline of every difference.

A row with an engine name scores the engine as `load_denoise`, `load_sr` or `load_separate`
gives it. So `dpdfnet` chooses its graph from the input. The row `dpdfnet-48k` is the fixed
checkpoint `dpdfnet2_48khz`.

## Commands

Run the commands from a clone of the repository.

```bash
uv pip install -e '.[benchmark]'
uv pip install -e '.[benchmark,deepfilternet]'   # for the deepfilternet rows

# name the clips of a set, once, and commit the manifest
python -m benchmarks.clips --set voicebank --n 100 --seed 1234
python -m benchmarks.clips --set voicebank --stats

# the baseline, then an engine
python -m benchmarks.run --engine input --condition noisy
python -m benchmarks.run --engine gtcrn --condition noisy

# a whole board: every engine of the kinds and the baseline, in one command
# (the engines that clean noise are of two kinds, denoise and enhance)
python -m benchmarks.run --kind denoise enhance --condition noisy snr0 snr5 snr10 snr20 clean
python -m benchmarks.run --kind sr --condition sr8k sr16k --skip-nc

# write the tables into the docs
python -m benchmarks.render
```

`run` writes `benchmarks/results/published/<condition>/<engine>.jsonl`. To publish a run,
commit its file. Give `--out` for a trial run. An engine that cannot load leaves
`<engine>.error` with the reason, and a later run that loads it removes that file. An engine
that the system kills in its first load leaves no such file, and the table names it under
"No result". A score that fails is stored in the row of its clip, and the run goes on. When
the metric process dies on two clips in a row, the run stops, and a second run continues. A run that stops continues at the next clip. It refuses a file that another
manifest, version, commit, scoring code or thread count made. The scoring code is `mix.py`,
`score.py` and `audiosronnx/_kaiser.py`. The commit ends in `-dirty` when the code
differs from it. A run from such a tree cannot be continued, and no table takes it.

| Option | Effect |
| :--- | :--- |
| `--limit N` | score the first N clips of the manifest |
| `--kind K...` | every engine of the kinds, and `input` |
| `--skip-nc` | leave out engines with non-commercial weights |
| `--threads N` | engine threads, BLAS threads and CPU cores (default 4) |
| `--retry-failed` | score the clips with an error again |
| `--part i/n` | score every n-th clip, from the i-th |

Join the parts of a split run into the file of one run:

```bash
python -m benchmarks.results merge OUT.jsonl PART1.jsonl PART2.jsonl
```

The merge refuses parts that lack a clip of the manifest, and names the clips. For a run
with `--limit N`, give the same `--limit`.

Compare two engines under one condition, for example to choose a default:

```bash
python -m benchmarks.results compare A.jsonl B.jsonl
```

It gives the difference of the two engines, clip by clip, with its own interval. Both means
are over the clips that the two engines scored. "No difference shown" marks an interval that
holds zero. Both runs must be whole, with one manifest, metrics version and thread count. Do
not compare two engines by their intervals against `input`.

`pytest -m benchmark` scores the first clips of the engines in `benchmarks/floors.json`
again. It compares them with the published rows and with the floor of the file. No floor is
set yet, so it skips while no result is published.

## Conditions

| Condition | Clip set | The engine gets | Engine kinds |
| :--- | :--- | :--- | :--- |
| `noisy` | `voicebank` | the noisy clip as published | denoise, enhance |
| `snr0`, `snr5`, `snr10`, `snr20` | `voicebank` | clean speech and noise at that SNR | denoise, enhance |
| `clean` | `voicebank` | clean speech, to show what the engine damages | denoise, enhance |
| `restore` | `vctk` | noise, reverberation and a 4 kHz low-pass | enhance |
| `sr8k`, `sr16k` | `vctk` | the clip at 8 or 16 kHz | bandwidth extension |
| `sep0db` | `vctk_pairs` | two speakers at equal power | separation |

- The room of `restore` is synthetic. Its direct-to-reverberant ratio is from 0 to 10 dB,
  chosen by the seed for each clip. The ratio counts one sample as the direct sound. With the
  usual window of 2.5 ms, the ratio is 0.5 dB higher at the median (0.3 to 0.9 dB).
- The SNR is over the whole clip, not over active speech.
- The noise of an `snr` condition is the residual of the clip: noisy minus clean, scaled to the SNR.
- The `sr` conditions use the resampler of the package. It is at about -15 dB just above the new
  Nyquist frequency. It is at -26 dB at 250 Hz above it for `sr8k` and at 500 Hz above it for
  `sr16k`, so a little energy folds back.

## Clip sets

| Set | Dataset | Speakers | Licence |
| :--- | :--- | :--- | :--- |
| `voicebank` | `JacobLinCool/VoiceBank-DEMAND-16k`, test split | 2 (p232 and p257) | CC BY 4.0 |
| `vctk`, `vctk_pairs` | `sanchit-gandhi/vctk`, `mic1` recordings | 109 in the dataset | CC BY 4.0 |

A VCTK set takes five clips of one speaker at most. The number is a choice of this benchmark:
a set of 100 clips then holds 20 speakers or more, and no voice has more than 5 % of the mean.
A result on `voicebank` describes two voices.

The manifest holds the dataset revision, the seed and the clip ids. A manifest that is made
again can differ, because numpy does not promise the same `Generator` stream in a later
version.

Clips of one speaker are not independent, but the bootstrap treats them so. The intervals are
then too narrow. This matters most on `voicebank`, which has two voices.

## Metrics

| Conditions | On the output alone | Against the clean reference |
| :--- | :--- | :--- |
| `noisy`, `snr*`, `clean` | DNSMOS, DNSMOS P.808 | SI-SDR, STOI, ESTOI, speaker similarity |
| `sr8k`, `sr16k` | SIGMOS | LSD, mel-L1, speaker similarity |
| `restore` | SIGMOS, DNSMOS, DNSMOS P.808 | ESTOI, STOI, MCD, log-F0 RMSE, speaker similarity |
| `sep0db` | | SI-SDR improvement and ESTOI, for the best order of the outputs |

Higher is better, except for LSD, mel-L1, MCD and log-F0 RMSE. SI-SDR is at most 100 dB, so under `clean`
read the mean and not the difference.

- DNSMOS and SIGMOS get the output at its own sample rate, and `speechonnxmetrics` resamples
  it. The metrics against the reference get 16 kHz audio, or 48 kHz under `sr8k` and `sr16k`.
- The result files hold every score. A table leaves out DNSMOS P.808, log-F0 RMSE, the SIGMOS
  dimensions other than OVRL, and STOI under `restore`.
- The benchmark keeps the default DNSMOS windows of `speechonnxmetrics`, which are those of
  Microsoft's `dnsmos_local.py`, as published DNSMOS figures use them. The script does not
  score each full window of 9.01 s. It loses the windows that start at 7 s to 23 s, so a clip
  of 17 s or more, and a short clip that repeats to that length, loses windows. It also counts
  whole seconds, so a clip of 10.5 s gets 1 of 2 windows. See
  [Long clips](https://github.com/TigreGotico/speechonnxmetrics/blob/dev/docs/metrics.md#long-clips)
  in `speechonnxmetrics`.
- LSD and mel-L1 grow with a difference of level, so the output first gets the RMS level of
  the reference. The other metrics get the output as it is.
- An output whose length differs from the reference by more than 1 % and more than 50 ms has
  no score for that clip.

Speaker similarity is `speechonnxmetrics.speaker.speaker_similarity`. It uses the model
`wespeaker-resnet34` (`Wespeaker/wespeaker-voxceleb-resnet34-LM`, CC BY 4.0).

## How to read a table

- **Difference to input** is the mean, over clips, of the engine score minus the `input` score of
  the same clip. The brackets give its 95 % bootstrap interval. **Pairs** is the number of clips
  with both scores. Below 20 pairs there is no interval.
- A `†` after an engine means that no difference from the first engine of the table is shown:
  the 95 % interval of their paired difference holds zero.
- The engines with no result for the condition are named under the table.
- A table with fewer than 20 common pairs for an engine says that its order can be chance.
- **Scored** and **Failed** count the clips with and without a score. The reason of each
  failure is below the table. A failed clip is not in the mean.
- **Delay ms** is the median delay of the output against the reference, from the peak of their
  cross-correlation. It is not corrected, so a metric against the reference sees a late
  output. A `*` marks a median above 1 ms. A clip counts only when the normalised correlation
  at the peak is 0.4 or more. With fewer than half of the clips, the table shows `—`.
  The limit is a choice of this benchmark, from a synthetic check: a signal with the
  magnitudes of the reference and random phase stays below it, and a late copy in noise at
  -5 dB SNR stays above it.
- A table takes runs of the whole committed manifest only, from an unchanged tree, with the
  metrics version, NumPy version, scoring code and thread count of `input`. `render` names
  each file that it leaves out, and refuses a file in the folder of another condition.
- An engine with failed clips comes after the complete engines.
- **Median RTF** is processing time divided by input duration. Speed and memory come from the
  clips of one CPU, which the table names.
- **Load s** is the time to build the engine and to make its model sessions. It holds no
  download and no inference. The operating system file cache is warm.
- **Peak MB** is the highest peak memory of the engine process up to a clip. A process of
  its own fills the clip cache and the model cache.
- **Model size** is the size of the model files. **Licence** is the licence of the weights.

---

[← Prev](not-shipped.md) · [Home](index.md)
