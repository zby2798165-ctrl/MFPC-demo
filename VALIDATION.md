# Synthetic demo validation

On 2026-12-01, the commands in the README were exercised on Windows with Python 3.12.16, NumPy 2.5.5 and CPU PyTorch 2.15.0. All nine unit tests passed. These include eight checks on peak construction, calibration state, replay and timing, plus a regression test for alarm thresholding. That test exercises both low and high current concentrations, with the issued bound exactly at and just below the alarm threshold.

The full demo completed 90 training steps and kept the forecaster frozen during all three replays. The six-lane ECI, six-lane OGD and eight-lane ECI runs recorded zero early updates. The largest absolute residual in the per-lane feedback identity was below 2 × 10⁻¹⁶.

Regenerating the synthetic input with seed 1403 reproduced all four shipped arrays element for element and reproduced the manifest contents. Reported timings in local output depend on the host machine.
