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

## Commands

Run the commands from a clone of the repository.

```bash
uv pip install -e '.[benchmark]'

# name the clips of a set, once, and commit the manifest
python -m benchmarks.clips --set voicebank --n 100 --seed 1234
python -m benchmarks.clips --set voicebank --stats

# the baseline, then an engine
python -m benchmarks.run --engine input --condition noisy
python -m benchmarks.run --engine gtcrn --condition noisy

# write the tables into the docs
python -m benchmarks.render
```

`run` writes `benchmarks/results/published/<condition>/<engine>.jsonl`. Give `--out` for a
trial run. A run that stops continues at the next clip. It refuses a file that another
manifest, version, commit or thread count made.

| Option | Effect |
| :--- | :--- |
| `--limit N` | score the first N clips of the manifest |
| `--threads N` | engine threads and CPU cores (default 4) |
| `--part i/n` | score every n-th clip, from the i-th |

Join the parts of a split run into the file of one run:

```bash
python -m benchmarks.results merge OUT.jsonl PART1.jsonl PART2.jsonl
```

`pytest -m benchmark` scores the first clips of the default engines again and compares them
with the published rows. It skips while no result is published.

## Conditions

| Condition | Clip set | The engine gets | Engine kinds |
| :--- | :--- | :--- | :--- |
| `noisy` | `voicebank` | the noisy clip as published | denoise, enhance |
| `snr0`, `snr5`, `snr10`, `snr20` | `voicebank` | clean speech and noise at that SNR | denoise, enhance |
| `clean` | `voicebank` | clean speech, to show what the engine damages | denoise, enhance |
| `restore` | `vctk` | noise, reverberation and a 4 kHz low-pass | enhance |
| `sr8k`, `sr16k` | `vctk` | the clip at 8 or 16 kHz | bandwidth extension |
| `sep0db` | `vctk_pairs` | two speakers at equal power | separation |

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
version. The committed manifest is the reference.

## Metrics

| Conditions | On the output alone | Against the clean reference |
| :--- | :--- | :--- |
| `noisy`, `snr*`, `clean` | DNSMOS | SI-SDR, STOI, ESTOI, speaker similarity |
| `sr8k`, `sr16k` | SIGMOS | LSD, mel-L1, speaker similarity |
| `restore` | SIGMOS, DNSMOS | ESTOI, MCD, speaker similarity |
| `sep0db` | | SI-SDR improvement and ESTOI, for the best order of the outputs |

Higher is better, except for LSD, mel-L1 and MCD. SI-SDR is at most 100 dB, so under `clean`
read the mean and not the difference.

Speaker similarity is `speechonnxmetrics.speaker.speaker_similarity`. It uses the model
`wespeaker-resnet34` (`Wespeaker/wespeaker-voxceleb-resnet34-LM`, CC BY 4.0).

## How to read a table

- **Difference to input** is the mean, over clips, of the engine score minus the `input` score of
  the same clip. The brackets give its 95 % bootstrap interval. **Pairs** is the number of clips
  with both scores.
- **Scored** and **Failed** count the clips with and without a score. The reason of each
  failure is below the table. A failed clip is not in the mean.
- **Median RTF** is processing time divided by input duration. Speed and memory come from the
  clips of one CPU, which the table names.
- **Load s** is the time to a loaded engine with its model sessions. It holds no download. The
  operating system file cache is warm.
- **Peak MB** is the highest peak memory of the engine process up to a clip.
- **Model size** is the size of the model files. **Licence** is the licence of the weights.

---

[← Prev](not-shipped.md) · [Home](index.md)
