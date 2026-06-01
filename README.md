# PT3 Reconvolution Lifetime Pipeline

This project extracts FLIM/TCSPC decay curves from PicoQuant `.pt3` files and fits sample decays with an IRF reconvolution model to estimate fluorescence lifetime.

The main script is:

```text
pt3_reconvolution_pipeline.py
```

## What It Does

The pipeline performs:

1. Read a PicoQuant `.pt3` IRF file.
2. Read one or more PicoQuant `.pt3` sample files from a batch folder.
3. Extract photon event information, including microtime/nanotime, macrotime/sync time, detector channel, and metadata where available.
4. Build microtime histograms for IRF and sample decay curves.
5. Normalize and baseline-correct the IRF.
6. Fit sample decay with iterative IRF reconvolution:

```text
I_fit(t) = IRF(t - t_shift) convolved with [A * exp(-t / tau)] + B
```

7. Save decay CSV files, diagnostic plots, residual plots, and a batch summary CSV.

## Installation

Create and activate a Python environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

If a `.pt3` reader fails, make sure these packages are installed:

```powershell
pip install ptufile phconvert tttrlib numpy pandas matplotlib scipy
```

## Configuration

Before running, edit the user settings near the top of `pt3_reconvolution_pipeline.py`.

Important settings:

```python
irf_pt3_file = r"E:\FSU internship\22-05-2026\LSM_37.pt3"
sample_batch_directory = r"E:\FSU internship\22-05-2026"
batch_results_folder_name = "结果"
exclude_irf_file_from_batch_samples = False

irf_selected_channel = None
sample_selected_channel = None

irf_microtime_resolution_ns = 0.004
sample_microtime_resolution_ns = 0.004
```

`irf_pt3_file` is the IRF measurement file.  
`sample_batch_directory` is the folder containing sample `.pt3` files.  
Every `.pt3` file in `sample_batch_directory` is processed as a sample unless `exclude_irf_file_from_batch_samples = True`.

## Running

From the project folder:

```powershell
python pt3_reconvolution_pipeline.py
```

The script processes all `.pt3` files in the configured sample folder. At the start of each run, it removes the old batch results folder and creates a fresh one, so old plots and CSV files do not mix with new results.

## Output

For a batch folder such as:

```text
E:\FSU internship\22-05-2026
```

the script creates:

```text
E:\FSU internship\22-05-2026\结果
```

Inside this folder, each sample gets its own output folder:

```text
结果\<sample_file_name_without_pt3>\
```

Typical outputs include:

```text
IRF_decay_curve.csv
sample_decay_curve.csv
sample_linear.png
sample_log.png
IRF_linear.png
IRF_log.png
reconvolution_fit_curve_only.png
reconvolution_residuals_raw.png
reconvolution_residuals_weighted.png
reconvolution_peak_region_zoom.png
irf_raw_vs_shifted.png
sample_vs_fit_peak_diagnostic.png
sample_linear_vs_reconvolution_fit.png
```

The batch-level summary is saved as:

```text
结果\batch_summary.csv
```

It contains:

```text
sample_file
output_folder
tau_ns
background
amplitude
t_shift_ns
reduced_chi_square
fit_success
error_message
```

## Notes About Hard-Coded Paths

The current script still uses local Windows paths in the user settings section, for example:

```python
irf_pt3_file = r"E:\FSU internship\22-05-2026\LSM_37.pt3"
sample_batch_directory = r"E:\FSU internship\22-05-2026"
```

These paths must be changed by each user before running on another computer. They are intentionally kept in the configuration block at the top of the script so the analysis logic does not need to be edited.

For a cleaner future version, these values could be moved to command-line arguments or a separate config file, but this project currently keeps the original workflow unchanged.

## GitHub Upload Notes

The `.gitignore` file excludes:

- Python cache files such as `__pycache__/`
- virtual environments such as `.venv/`
- generated plots and CSV output files
- batch result folders such as `结果/`
- large PicoQuant raw data files such as `.pt3`, `.ptu`, and `.ht3`

Raw experiment data should usually not be committed to GitHub because it can be large and may contain unpublished measurement data.
