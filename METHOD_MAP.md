# Method map

The public example implements a peak-forecast replay with interleaved signed feedback. Symbols below refer to the computations in [src/core.py](src/core.py).

| Operation | Code | Implementation |
| --- | --- | --- |
| Fit the forecaster | `SmallAR`, `features`, `train_forecaster` | Fit a conditional Gaussian model on synthetic training observations, then freeze its parameters. |
| Generate futures | `sample_paths` | Sample complete 360-step paths from the latest 600 observations. The default path count is 12. |
| Construct the peak forecast | `peak_center`, `order_quantile` | Take each path's maximum over offsets 181–360. Select the peak at rank `ceil(K × (1 − alpha))` in the sorted sample. |
| Initialize a lane | `calibration_centers`, `initialize` | Form peak residuals on the calibration partition. Initialize the offset from that lane's residual order statistic. |
| Issue a bound | `MatureCalibrator.issue` | Assign the scheduled issuance to one lane by index modulo lane count. Store its base peak, signed offset, upper bound, due time, and state version. |
| Apply mature feedback | `MatureCalibrator.advance`, `amplitude` | On complete future observations, compute signed error against the issued bound. Each update uses the binary miss indicator. ECI also adds the signed logistic magnitude term. Incomplete labels expire. |
| Check the update identity | `MatureCalibrator.identity_error` | Check the telescoping identity separately on each lane's completed updates. |
| Issue and suppress alarms | `replay` | For a finite input history, score the tick. A bound at or above the concentration threshold triggers an alarm outside the fixed, delivery-based cooldown. |
| Match and score warnings | `evaluate` | Parse contiguous observed concentration events, merge observed gaps of at most 60 seconds, and match an eligible delivered alarm to each onset at most once. |

For signed error `e = observed_peak − issued_bound`, let `z = e / rho` and `s = sigmoid(z)`. In this demo an ECI lane updates its offset by `eta × (1[e > 0] − alpha + z × s × (1 − s))`. OGD omits the last term. Lane count is `ceil((horizon + additional_delay) / stride)`. Due feedback is applied before the next issuance on the same tick.

The supplied forecaster is a small autoregressive model. The formal study uses a pretrained trajectory model and uses six interleaved routes with a shared one-sided correction. In that protocol, complete labels mature after 360 seconds (480 with the additional transport delay), and selected mature errors form representatives in fixed 540-second arrival-time blocks; route count stays at six in both delay settings. The demo has no implementation of that rule, of the study's result tables, or of its date-block uncertainty analysis. Generation time is measured on the demonstration machine and reused across variants for a common delivery trace.
