# MFPC synthetic demo

This example trains a small Gaussian autoregressive forecaster on a generated methane concentration stream. Every 60 seconds, it samples future paths from the latest 600 seconds of observations, extracts each path's maximum over forecast seconds 181–360, and calibrates the resulting peak quantile. The replay saves the issued bound and waits until its target has matured before updating the calibration state.

Three runs share the same sampled peak forecasts and generation-latency trace. Two compare signed error-quantified conformal inference (ECI) and online gradient descent (OGD) on six interleaved lanes. The third adds 120 seconds of feedback delay and uses eight interleaved lanes.

The example illustrates the interleaved, signed-feedback variant. The research protocol issues predictions on six interleaved routes and shares a one-sided correction across them. Mature errors are aggregated into representatives in fixed 540-second arrival-time blocks; the global issuance step remains 60 seconds. The pretrained research model and its representative-based update are outside the scope of this implementation. All included observations are synthetic.

## Run

Use Python 3.12 with NumPy and PyTorch. A CPU is sufficient. Run the commands from the repository root.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_demo.py --output outputs/example
```

**Linux or macOS**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python run_demo.py --output outputs/example
```

The first run fits the forecaster and writes `metrics.json`, `training.json`, per-run predictions and feedback, and a local model checkpoint to the chosen directory. Each later run fits a fresh forecaster. The default configuration is in [config.json](config.json).

## Alarm rule

The demo issues one prediction at each scheduled tick with a complete, finite history. An issued upper bound at or above 1.0% CH₄ is an alarm candidate. Current concentration enters the forecast history. It is not an additional alarm threshold.

A delivered alarm starts a 60-second cooldown. Candidates delivered before its end are suppressed and do not restart the timer. A candidate delivered exactly at the end can trigger another alarm. A prolonged exceedance can therefore generate another alarm after the cooldown expires. For scoring, observed concentration episodes have a separate definition and are matched to eligible delivered alarms one-to-one.

The [method map](METHOD_MAP.md) describes the forecast, feedback and evaluation functions. The [data card](data/DATA_CARD.md) documents the included sample and how to regenerate it.
