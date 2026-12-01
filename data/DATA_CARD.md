# Synthetic concentration data

The generator combines a sinusoidal baseline, Gaussian-shaped concentration peaks and random noise with seed 1403. Values are simulated CH₄ concentration expressed as percent by volume, at one sample per second.

| Array in `sample.npz` | Duration | Role |
| --- | --- | --- |
| `train` | 3,000 s | Fit the small autoregressive model |
| `development` | 1,800 s | Separate development partition, unused by the fixed demo configuration |
| `calibration` | 3,600 s | Initialize lane offsets |
| `test_stream` | 4,200 s | Replay and evaluate warnings |

Each partition is generated as a separate chronological stream. Forecast histories and future target windows stay within a partition. The test-stream peak is derived from the observed future after all 360 seconds have elapsed. The tests inject missing values separately to exercise the feedback rule on incomplete observations.

The included archive contains four one-dimensional float32 arrays. To regenerate it and its [manifest](manifest.json), run `python data/generate.py` with the environment described in the repository README. The stream contains no observations from the mine dataset.
