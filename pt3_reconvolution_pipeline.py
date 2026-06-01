"""
Full PicoQuant PT3 -> IRF/sample decay -> IRF reconvolution fitting pipeline.

Install dependencies in the PyCharm terminal if needed:
    pip install ptufile phconvert tttrlib numpy pandas matplotlib scipy

Pipeline:
    IRF.pt3    -> IRF microtime histogram
    sample.pt3 -> sample microtime histogram
    IRF + sample decay -> iterative reconvolution fitting
    output fitted fluorescence lifetime tau / ns

The main fitting model is:
    I_fit(t) = IRF(t - t_shift) convolved with [A * exp(-t / tau)] + B
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import fftconvolve


# =========================
# User settings
# =========================

# Change these two paths for your own experiment.
irf_pt3_file = r"E:\FSU internship\22-05-2026\LSM_37.pt3"
sample_pt3_file = r"E:\FSU internship\29-04-2026\LSM_21-0mol.pt3"
sample_batch_directory = r"E:\FSU internship\22-05-2026"
batch_results_folder_name = "结果"
exclude_irf_file_from_batch_samples = False

# Use None for all detector channels, or set an integer such as 0, 1, 2...
irf_selected_channel: Optional[int] = None
sample_selected_channel: Optional[int] = None

# Used only if the reader cannot get microtime/nanotime resolution from metadata.
irf_microtime_resolution_ns: Optional[float] = 0.004
sample_microtime_resolution_ns: Optional[float] = 0.004

# Fit residuals and plots ignore the first fraction of the decay. The ignored
# region is not drawn in plots, and the original time axis is not reset by default.
ignore_fraction = 0.1
plot_log_scale = True
keep_original_time_axis = True
plot_only_analysis_region = True
time_alignment_plot_only_analysis_region = False

# IRF FWHM can optionally ignore the same initial region. This is useful when
# the earliest bins contain sync leakage or electronics artifacts.
ignore_initial_for_irf_fwhm = True

baseline_fraction = 0.05
use_poisson_weighting = True

A_init: Optional[float] = None
tau_init_ns = 3.0
B_init: Optional[float] = None
t_shift_init_ns = 0.0

# No artificial upper limit for lifetime tau. A tiny positive lower bound is
# kept only because the exponential model exp(-t / tau) is undefined at tau = 0.
tau_bounds_ns = (1e-12, np.inf)
unrestricted_t_shift_bounds_ns = (-np.inf, np.inf)
t_shift_bounds_ns = (-np.inf, np.inf)

output_dir = r"C:\Users\12036\Documents\New project\pt3_reconvolution_pipeline_outputs"


# =========================
# Data containers
# =========================


@dataclass
class PT3RawData:
    backend: str
    raw: Any
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PhotonEvents:
    """Normalized photon event arrays.

    macrotime/sync time:
        Coarse photon arrival time in sync periods or macro clock ticks. It
        tells where a photon occurred in the full acquisition timeline.

    microtime/nanotime:
        Fine photon delay inside one laser repetition period. FLIM/TCSPC decay
        curves use a microtime histogram because fluorescence lifetime is
        encoded as delay after the excitation/sync pulse.
    """

    macrotime: np.ndarray
    microtime: np.ndarray
    detector: np.ndarray
    routing: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DecayCurve:
    time_ns: np.ndarray
    counts: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FWHMResult:
    peak_index: int
    peak_time_ns: float
    peak_counts: float
    baseline: float
    half_max: float
    left_time_ns: float
    right_time_ns: float
    fwhm_ns: float
    hw_ns: float


@dataclass
class FitResult:
    amplitude: float
    tau_ns: float
    background: float
    t_shift_ns: float
    reduced_chi_square: float
    model_counts: np.ndarray
    residuals: np.ndarray
    success: bool
    message: str


# =========================
# PT3 loading and extraction
# =========================


def _import_or_none(module_name: str) -> Any:
    try:
        return __import__(module_name, fromlist=["*"])
    except ImportError:
        return None


def _first_metadata_value(metadata: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    """Read metadata from flat or lightly nested dictionaries."""

    for key in keys:
        if key in metadata and metadata[key] is not None:
            return metadata[key]

    for value in metadata.values():
        if isinstance(value, dict):
            found = _first_metadata_value(value, keys)
            if found is not None:
                return found
    return None


def _as_first_scalar(value: Any, field_name: str) -> float:
    """Convert scalar-like metadata values, including arrays, to one float."""

    array = np.asarray(value)
    if array.ndim == 0:
        return float(array)

    for item in array.ravel():
        try:
            scalar = float(item)
        except (TypeError, ValueError):
            continue
        if np.isfinite(scalar):
            return scalar

    raise ValueError(
        f"Metadata field '{field_name}' does not contain a numeric scalar: {value!r}"
    )


def _metadata_scalar(metadata: Dict[str, Any], keys: Tuple[str, ...]) -> Optional[float]:
    for key in keys:
        value = _first_metadata_value(metadata, (key,))
        if value is not None:
            try:
                return _as_first_scalar(value, key)
            except Exception:
                continue
    return None


def _get_attr_or_call(obj: Any, names: Tuple[str, ...]) -> Any:
    """Try common tttrlib-style method/property names."""

    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            return value() if callable(value) else value
    return None


def load_pt3_file(file_path: str | os.PathLike[str]) -> PT3RawData:
    """Load a PicoQuant .pt3 file with phconvert, tttrlib, or ptufile.

    phconvert is tried first because it has a known PT3 reader. tttrlib is also
    supported when installed. ptufile is checked, but many ptufile versions are
    mainly for .ptu files; if it cannot read .pt3, the error message says so.
    """

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PT3 file does not exist: {path}")
    if path.suffix.lower() != ".pt3":
        raise ValueError(f"Expected a .pt3 file, got: {path.suffix}")

    errors = []

    phconvert = _import_or_none("phconvert")
    if phconvert is None:
        errors.append("phconvert is not installed. Install with: pip install phconvert")
    else:
        try:
            from phconvert import pqreader

            raw = pqreader.load_pt3(str(path))
            metadata = raw[3] if isinstance(raw, tuple) and len(raw) >= 4 else {}
            return PT3RawData(backend="phconvert", raw=raw, metadata=metadata or {})
        except Exception as exc:
            errors.append(f"phconvert could not read this .pt3 file: {exc}")

    tttrlib = _import_or_none("tttrlib")
    if tttrlib is None:
        errors.append("tttrlib is not installed. Install with: pip install tttrlib")
    else:
        try:
            raw = tttrlib.TTTR(str(path), "PT3")
            metadata = {}
            for name in ("header", "get_header", "metadata", "get_metadata"):
                value = _get_attr_or_call(raw, (name,))
                if isinstance(value, dict):
                    metadata.update(value)
            return PT3RawData(backend="tttrlib", raw=raw, metadata=metadata)
        except Exception as exc:
            errors.append(f"tttrlib could not read this .pt3 file: {exc}")

    ptufile = _import_or_none("ptufile")
    if ptufile is None:
        errors.append("ptufile is not installed. Install with: pip install ptufile")
    else:
        try:
            if hasattr(ptufile, "imread"):
                raw = ptufile.imread(str(path))
            elif hasattr(ptufile, "PtuFile"):
                raw = ptufile.PtuFile(str(path))
            else:
                raise RuntimeError("installed ptufile exposes no imread/PtuFile reader")
            return PT3RawData(backend="ptufile", raw=raw, metadata={})
        except Exception as exc:
            errors.append(
                "ptufile could not read this .pt3 file. ptufile commonly supports "
                f".ptu rather than .pt3; try phconvert or tttrlib for .pt3: {exc}"
            )

    message = [
        "Unable to read the .pt3 file with the available backends.",
        "Recommended installation:",
        "    pip install phconvert numpy pandas matplotlib scipy",
        "Optional alternatives:",
        "    pip install tttrlib ptufile",
        "Backend details:",
        *[f"  - {err}" for err in errors],
    ]
    raise RuntimeError("\n".join(message))


def extract_photon_events(raw_data: PT3RawData) -> PhotonEvents:
    """Extract macrotime, microtime/nanotime, detector, and routing arrays."""

    backend = raw_data.backend
    raw = raw_data.raw
    metadata = dict(raw_data.metadata or {})

    if backend == "phconvert":
        if not isinstance(raw, tuple) or len(raw) < 4:
            raise RuntimeError("Unexpected phconvert PT3 output structure.")

        macrotime = np.asarray(raw[0])
        detector = np.asarray(raw[1])
        microtime = np.asarray(raw[2])
        metadata.update(raw[3] or {})
        routing = detector.copy()

    elif backend == "tttrlib":
        macrotime = _get_attr_or_call(
            raw,
            (
                "get_macro_times",
                "get_macrotime",
                "get_timestamps",
                "macro_times",
                "macrotime",
                "timestamps",
            ),
        )
        microtime = _get_attr_or_call(
            raw,
            (
                "get_micro_times",
                "get_microtime",
                "get_nanotimes",
                "micro_times",
                "microtime",
                "nanotimes",
            ),
        )
        detector = _get_attr_or_call(
            raw,
            (
                "get_detectors",
                "get_detector_channels",
                "get_routing_channels",
                "detectors",
                "detector",
                "routing_channels",
            ),
        )
        routing = _get_attr_or_call(raw, ("get_routing_channels", "routing_channels"))

        if macrotime is None or microtime is None or detector is None:
            raise RuntimeError(
                "tttrlib loaded the file, but macrotime, microtime, or detector "
                "arrays were not found in the tttrlib object."
            )

        macrotime = np.asarray(macrotime)
        microtime = np.asarray(microtime)
        detector = np.asarray(detector)
        routing = None if routing is None else np.asarray(routing)

    elif backend == "ptufile":
        raise RuntimeError(
            "ptufile loaded the file, but this script cannot extract PT3 photon "
            "events from ptufile output. Use phconvert or tttrlib for .pt3."
        )

    else:
        raise RuntimeError(f"Unsupported reader backend: {backend}")

    if microtime is None or len(microtime) == 0:
        raise RuntimeError("Missing or empty microtime/nanotime data.")
    if macrotime is None or detector is None:
        raise RuntimeError("Missing macrotime or detector channel data.")
    if not (len(macrotime) == len(microtime) == len(detector)):
        raise RuntimeError(
            "Photon event arrays have inconsistent lengths: "
            f"macrotime={len(macrotime)}, microtime={len(microtime)}, "
            f"detector={len(detector)}"
        )

    return PhotonEvents(
        macrotime=macrotime,
        microtime=microtime,
        detector=detector,
        routing=routing,
        metadata=metadata,
    )


def _microtime_resolution_ns(
    metadata: Dict[str, Any],
    manual_resolution_ns: Optional[float],
) -> float:
    value = _metadata_scalar(
        metadata,
        (
            "nanotimes_unit",
            "microtime_resolution",
            "microtime_resolution_s",
            "tcspc_resolution",
            "MeasDesc_Resolution",
            "Resolution",
        ),
    )

    if value is not None:
        # phconvert usually reports nanotimes_unit in seconds. Values already
        # larger than 1e-3 are treated as ns.
        return value * 1e9 if value < 1e-3 else value

    if manual_resolution_ns is None:
        raise RuntimeError(
            "Missing microtime/nanotime resolution in metadata. Set the manual "
            "resolution parameter, for example 0.004 for 4 ps."
        )
    if manual_resolution_ns <= 0:
        raise ValueError("Manual microtime resolution must be positive.")
    return float(manual_resolution_ns)


def _num_tcspc_bins(metadata: Dict[str, Any], microtime: np.ndarray) -> int:
    value = _metadata_scalar(
        metadata,
        (
            "nanotimes_num",
            "number_of_tcspc_bins",
            "tcspc_num_bins",
            "NumBins",
        ),
    )
    if value is not None:
        bins = int(value)
        if bins > int(np.max(microtime)):
            return bins
    return int(np.max(microtime)) + 1


def _metadata_summary(metadata: Dict[str, Any]) -> Dict[str, Optional[float]]:
    sync_rate = _metadata_scalar(
        metadata,
        (
            "sync_rate",
            "SyncRate",
            "repetition_rate",
            "laser_repetition_rate",
            "TTResult_SyncRate",
        ),
    )
    duration = _metadata_scalar(
        metadata,
        ("acquisition_duration", "measurement_duration", "MeasDesc_AcquisitionTime"),
    )
    return {"sync_rate": sync_rate, "measurement_duration": duration}


def _print_channel_counts(label: str, events: PhotonEvents) -> Dict[int, int]:
    channels, counts = np.unique(events.detector, return_counts=True)
    channel_counts = {int(ch): int(count) for ch, count in zip(channels, counts)}

    print(f"{label} detector channel photon counts:")
    for channel in sorted(channel_counts):
        print(f"  channel {channel}: {channel_counts[channel]}")

    return channel_counts


def filter_by_channel(
    events: PhotonEvents,
    selected_channel: Optional[int],
) -> PhotonEvents:
    """Return events from one detector channel, or all events if None."""

    if len(events.microtime) == 0:
        raise RuntimeError("Photon events are empty before channel filtering.")

    channels, counts = np.unique(events.detector, return_counts=True)
    available = {int(ch): int(count) for ch, count in zip(channels, counts)}

    if selected_channel is None:
        return events

    if int(selected_channel) not in available:
        raise ValueError(
            f"selected_channel={selected_channel} does not exist. "
            f"Available detector channels: {sorted(available)}"
        )

    mask = events.detector == selected_channel
    if not np.any(mask):
        raise RuntimeError(f"No photons remain after filtering channel {selected_channel}.")

    routing = None if events.routing is None else events.routing[mask]
    return PhotonEvents(
        macrotime=events.macrotime[mask],
        microtime=events.microtime[mask],
        detector=events.detector[mask],
        routing=routing,
        metadata=events.metadata,
    )


def build_microtime_histogram(
    events: PhotonEvents,
    microtime_resolution_ns: float,
) -> DecayCurve:
    """Build a TCSPC microtime/nanotime histogram.

    The time axis is converted from bin index to ns with:
        time_ns = microtime_bin_index * microtime_resolution_ns
    """

    if len(events.microtime) == 0:
        raise RuntimeError("Cannot build histogram: photon events are empty.")

    microtime = np.asarray(events.microtime)
    if np.any(~np.isfinite(microtime)):
        raise ValueError("microtime/nanotime contains NaN or infinite values.")
    if np.any(microtime < 0):
        raise ValueError("microtime/nanotime contains negative values.")

    microtime_int = microtime.astype(np.int64)
    n_bins = _num_tcspc_bins(events.metadata, microtime_int)
    counts = np.bincount(microtime_int, minlength=n_bins).astype(float)
    time_ns = np.arange(len(counts), dtype=float) * microtime_resolution_ns

    if np.all(counts == 0):
        raise ValueError("Histogram counts are all zero.")

    metadata = dict(events.metadata)
    metadata["microtime_resolution_ns"] = microtime_resolution_ns
    metadata["tcspc_bins"] = n_bins
    return DecayCurve(time_ns=time_ns, counts=counts, metadata=metadata)


# =========================
# Decay saving and plotting
# =========================


def _validate_decay_arrays(
    time_ns: np.ndarray,
    counts: np.ndarray,
    label: str,
) -> Tuple[np.ndarray, np.ndarray]:
    time_ns = np.asarray(time_ns, dtype=float)
    counts = np.asarray(counts, dtype=float)

    if time_ns.ndim != 1 or counts.ndim != 1:
        raise ValueError(f"{label}: time_ns and counts must be 1-dimensional.")
    if len(time_ns) != len(counts):
        raise ValueError(f"{label}: time_ns and counts have different lengths.")
    if len(time_ns) == 0:
        raise ValueError(f"{label}: decay curve is empty.")
    if np.any(~np.isfinite(time_ns)):
        raise ValueError(f"{label}: time_ns contains NaN or infinite values.")
    if np.any(~np.isfinite(counts)):
        raise ValueError(f"{label}: counts contains NaN or infinite values.")
    if np.any(counts < 0):
        raise ValueError(f"{label}: counts contains negative values.")
    if len(time_ns) > 1 and np.any(np.diff(time_ns) <= 0):
        raise ValueError(f"{label}: time_ns must be strictly increasing.")

    return time_ns, counts


def save_decay_csv(
    time_ns: np.ndarray,
    counts: np.ndarray,
    output_path: str | os.PathLike[str],
) -> None:
    """Save two-column decay CSV: time_ns, counts."""

    try:
        time_ns, counts = _validate_decay_arrays(time_ns, counts, "CSV")
        df = pd.DataFrame({"time_ns": time_ns, "counts": counts.astype(np.int64)})
        df.to_csv(output_path, index=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to save CSV file '{output_path}': {exc}") from exc


def ignore_initial_data_for_plot(
    time_ns: np.ndarray,
    counts: np.ndarray,
    fraction: float = ignore_fraction,
    keep_time_axis: bool = keep_original_time_axis,
    label: str = "decay",
    print_summary: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Return only the post-initial portion of a decay curve for plotting.

    The first 10% can contain sync leakage, prompt scatter, electronics ringing,
    or other early-time artifacts that make the visually important decay tail
    hard to inspect. For plotting we can hide that region entirely.

    By default the time axis is not reset. Keeping the original time axis means
    plotted peak positions, fit ranges, and CSV bin coordinates still refer to
    the same physical TCSPC time values. Resetting to 0 ns would make the plot
    easier to read locally but harder to compare with the full data.
    """

    time_ns, counts = _validate_decay_arrays(time_ns, counts, label)
    if not (0.0 <= fraction < 1.0):
        raise ValueError("ignore_fraction must be >= 0 and < 1.")

    ignore_bins = int(len(time_ns) * fraction)
    if ignore_bins >= len(time_ns):
        raise ValueError("Ignoring the initial data leaves no points to plot.")

    time_plot = time_ns[ignore_bins:].copy()
    counts_plot = counts[ignore_bins:].copy()
    if len(time_plot) == 0:
        raise ValueError("Ignoring the initial data leaves no points to plot.")

    if not keep_time_axis:
        time_plot = time_plot - time_plot[0]

    if print_summary:
        print(f"\nPlotting summary ({label})")
        print(f"total bins: {len(time_ns)}")
        print(f"ignored bins: {ignore_bins}")
        print(f"ignored fraction: {fraction:.12g}")
        print(
            "original time range: "
            f"{float(time_ns[0]):.12g} to {float(time_ns[-1]):.12g} ns"
        )
        print(
            "plotted time range: "
            f"{float(time_plot[0]):.12g} to {float(time_plot[-1]):.12g} ns"
        )
        print(f"number of plotted bins: {len(time_plot)}")

    return time_plot, counts_plot, ignore_bins


def plot_decay_linear(
    time_ns: np.ndarray,
    counts: np.ndarray,
    output_path: str | os.PathLike[str],
    title: str,
    print_summary: bool = True,
) -> None:
    """Save a linear-y decay plot after hiding the first ignored fraction."""

    try:
        import matplotlib.pyplot as plt

        time_plot, counts_plot, _ = ignore_initial_data_for_plot(
            time_ns,
            counts,
            fraction=ignore_fraction,
            keep_time_axis=keep_original_time_axis,
            label=title,
            print_summary=print_summary,
        )

        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
        ax.plot(time_plot, counts_plot, linewidth=1.2)
        ax.set_xlabel("time / ns")
        ax.set_ylabel("counts")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)
    except Exception as exc:
        raise RuntimeError(f"Failed to save linear PNG file '{output_path}': {exc}") from exc


def plot_decay_log(
    time_ns: np.ndarray,
    counts: np.ndarray,
    output_path: str | os.PathLike[str],
    title: str,
    print_summary: bool = True,
) -> None:
    """Save a log-y decay plot after hiding the first ignored fraction."""

    try:
        import matplotlib.pyplot as plt

        time_plot, counts_plot, _ = ignore_initial_data_for_plot(
            time_ns,
            counts,
            fraction=ignore_fraction,
            keep_time_axis=keep_original_time_axis,
            label=title,
            print_summary=print_summary,
        )

        # Log plots cannot display zero counts. Use only positive-count bins so
        # the y-axis remains mathematically valid without altering the data.
        mask = counts_plot > 0
        if not np.any(mask):
            raise ValueError(f"{title}: cannot make log plot because all plotted counts are zero.")

        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
        ax.plot(time_plot[mask], counts_plot[mask], linewidth=1.2)
        ax.set_yscale("log")
        ax.set_xlabel("time / ns")
        ax.set_ylabel("counts")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)
    except Exception as exc:
        raise RuntimeError(f"Failed to save log PNG file '{output_path}': {exc}") from exc


def plot_decay_curve(
    time_ns: np.ndarray,
    counts: np.ndarray,
    output_path: str | os.PathLike[str],
    title: str,
    log_y: bool = False,
) -> None:
    """Compatibility wrapper: save a linear or log plot using the new crop rule."""

    if log_y:
        plot_decay_log(time_ns, counts, output_path, title, print_summary=False)
    else:
        plot_decay_linear(time_ns, counts, output_path, title, print_summary=True)


# =========================
# IRF preprocessing and FWHM
# =========================


def estimate_baseline(
    counts: np.ndarray,
    fraction: float = baseline_fraction,
    peak_index: Optional[int] = None,
) -> float:
    """Estimate baseline from a pre-peak region or from the first fraction."""

    counts = np.asarray(counts, dtype=float)
    if len(counts) < 3:
        raise ValueError("Baseline estimation needs at least 3 bins.")
    if np.any(~np.isfinite(counts)):
        raise ValueError("Baseline estimation received NaN or infinite counts.")
    if not (0.0 < fraction <= 1.0):
        raise ValueError("baseline_fraction must be > 0 and <= 1.")

    min_bins = 3
    if peak_index is None:
        peak_index = int(np.argmax(counts))

    if peak_index >= min_bins:
        stop = max(min_bins, int(peak_index * 0.8))
        baseline_region = counts[:stop]
    else:
        baseline_bins = max(min_bins, int(len(counts) * fraction))
        baseline_region = counts[:baseline_bins]

    if len(baseline_region) < min_bins:
        raise ValueError("Baseline region is too short.")

    return float(np.median(baseline_region))


def normalize_irf(irf_counts: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    """Baseline-subtract, clip negative values, and area-normalize the IRF.

    The IRF is the instrument response function: the measured response to an
    effectively prompt signal. It captures laser pulse width, detector timing
    jitter, electronics response, and timing-bin effects.
    """

    irf_counts = np.asarray(irf_counts, dtype=float)
    if np.any(~np.isfinite(irf_counts)):
        raise ValueError("IRF counts contain NaN or infinite values.")
    if np.any(irf_counts < 0):
        raise ValueError("IRF counts contain negative values.")
    if np.all(irf_counts == 0):
        raise ValueError("IRF counts are all zero.")

    baseline = estimate_baseline(
        irf_counts,
        fraction=baseline_fraction,
        peak_index=int(np.argmax(irf_counts)),
    )
    corrected = irf_counts - baseline
    corrected[corrected < 0] = 0.0

    area = float(np.sum(corrected))
    if area <= 0:
        raise ValueError("IRF is all zero after baseline subtraction.")

    return corrected / area, baseline, corrected


def interpolate_crossing_time(
    t1: float,
    y1: float,
    t2: float,
    y2: float,
    level: float,
) -> float:
    """Linearly interpolate where a segment crosses a target count level."""

    t1, y1, t2, y2, level = map(float, (t1, y1, t2, y2, level))
    if not all(np.isfinite(v) for v in (t1, y1, t2, y2, level)):
        raise ValueError("Crossing interpolation received non-finite values.")
    if not (min(y1, y2) <= level <= max(y1, y2)):
        raise ValueError("Segment does not cross the target level.")
    if y1 == y2:
        if y1 == level:
            return 0.5 * (t1 + t2)
        raise ValueError("Cannot interpolate a flat non-crossing segment.")

    return t1 + (level - y1) * (t2 - t1) / (y2 - y1)


def _segment_crosses_level(y1: float, y2: float, level: float) -> bool:
    return (y1 - level) * (y2 - level) <= 0


def find_peak_and_fwhm(
    time_ns: np.ndarray,
    counts: np.ndarray,
    ignore_initial: bool = False,
    ignore_fraction_for_fwhm: float = ignore_fraction,
) -> FWHMResult:
    """Find peak and FWHM with linear-interpolated half-maximum crossings."""

    time_ns, counts = _validate_decay_arrays(time_ns, counts, "FWHM")
    if np.all(counts == 0):
        raise ValueError("Cannot calculate FWHM because counts are all zero.")

    ignore_bins = int(len(counts) * ignore_fraction_for_fwhm) if ignore_initial else 0
    if ignore_bins >= len(counts):
        raise ValueError("Ignoring the initial region leaves no data for FWHM.")

    analysis_time = time_ns[ignore_bins:]
    analysis_counts = counts[ignore_bins:]

    baseline = estimate_baseline(
        analysis_counts,
        fraction=baseline_fraction,
        peak_index=int(np.argmax(analysis_counts)),
    )
    peak_analysis_index = int(np.argmax(analysis_counts))
    peak_index = ignore_bins + peak_analysis_index
    peak_counts = float(counts[peak_index])

    if peak_analysis_index <= 0:
        raise ValueError("IRF peak is too close to the analysis start for left FWHM crossing.")
    if peak_analysis_index >= len(analysis_counts) - 1:
        raise ValueError("IRF peak is too close to the analysis end for right FWHM crossing.")
    if peak_counts <= baseline:
        raise ValueError("IRF peak is not above baseline; cannot calculate FWHM.")

    half_max = float(baseline + 0.5 * (peak_counts - baseline))

    left_time = None
    for i in range(peak_analysis_index, 0, -1):
        y1 = float(analysis_counts[i - 1])
        y2 = float(analysis_counts[i])
        if _segment_crosses_level(y1, y2, half_max):
            left_time = interpolate_crossing_time(
                analysis_time[i - 1],
                y1,
                analysis_time[i],
                y2,
                half_max,
            )
            break

    if left_time is None:
        raise ValueError("Could not find IRF left half-maximum crossing.")

    right_time = None
    for i in range(peak_analysis_index, len(analysis_counts) - 1):
        y1 = float(analysis_counts[i])
        y2 = float(analysis_counts[i + 1])
        if _segment_crosses_level(y1, y2, half_max):
            right_time = interpolate_crossing_time(
                analysis_time[i],
                y1,
                analysis_time[i + 1],
                y2,
                half_max,
            )
            break

    if right_time is None:
        raise ValueError("Could not find IRF right half-maximum crossing.")

    fwhm = float(right_time - left_time)
    if fwhm <= 0:
        raise ValueError("Calculated IRF FWHM is not positive.")

    return FWHMResult(
        peak_index=peak_index,
        peak_time_ns=float(time_ns[peak_index]),
        peak_counts=peak_counts,
        baseline=baseline,
        half_max=half_max,
        left_time_ns=float(left_time),
        right_time_ns=float(right_time),
        fwhm_ns=fwhm,
        hw_ns=0.5 * fwhm,
    )


# =========================
# Reconvolution fitting
# =========================


def _bin_width_ns(time_ns: np.ndarray, label: str) -> float:
    diffs = np.diff(np.asarray(time_ns, dtype=float))
    width = float(np.median(diffs))
    if width <= 0:
        raise ValueError(f"{label} bin width must be positive.")
    if not np.allclose(diffs, width, rtol=1e-4, atol=max(1e-12, width * 1e-4)):
        print(f"WARNING: {label} time axis is not perfectly uniform; using median dt.")
    return width


def _area_normalize_nonnegative(values: np.ndarray, label: str) -> np.ndarray:
    values = np.asarray(values, dtype=float).copy()
    values[values < 0] = 0.0
    area = float(np.sum(values))
    if area <= 0:
        raise ValueError(f"{label} is all zero and cannot be normalized.")
    return values / area


def resample_irf_to_sample_time(
    irf_time_ns: np.ndarray,
    irf_norm_counts: np.ndarray,
    sample_time_ns: np.ndarray,
) -> np.ndarray:
    """Put the normalized IRF on the sample time axis.

    If bin width or axis length differs, interpolation is used. All fitting
    afterwards uses the sample time axis.
    """

    irf_time_ns, irf_norm_counts = _validate_decay_arrays(
        irf_time_ns,
        irf_norm_counts,
        "IRF resampling",
    )
    sample_time_ns = np.asarray(sample_time_ns, dtype=float)

    irf_dt = _bin_width_ns(irf_time_ns, "IRF")
    sample_dt = _bin_width_ns(sample_time_ns, "sample")

    same_grid = (
        len(irf_time_ns) == len(sample_time_ns)
        and np.allclose(irf_time_ns, sample_time_ns, rtol=1e-7, atol=max(1e-12, sample_dt * 1e-4))
    )
    same_bin_width = np.isclose(irf_dt, sample_dt, rtol=1e-4, atol=max(1e-12, sample_dt * 1e-4))

    if same_grid:
        return _area_normalize_nonnegative(irf_norm_counts, "IRF on sample axis")

    if not same_bin_width:
        print(
            "IRF and sample bin widths differ; interpolating IRF to sample time axis "
            f"({irf_dt:.12g} ns -> {sample_dt:.12g} ns)."
        )
    else:
        print("IRF and sample axes differ; interpolating IRF to sample time axis.")

    resampled = np.interp(sample_time_ns, irf_time_ns, irf_norm_counts, left=0.0, right=0.0)
    return _area_normalize_nonnegative(resampled, "resampled IRF")


def shift_irf(
    sample_time_ns: np.ndarray,
    irf_on_sample_axis: np.ndarray,
    t_shift_ns: float,
) -> np.ndarray:
    """Shift IRF by interpolation: shifted_irf(t) = irf(t - t_shift).

    t_shift is fitted because the IRF and sample decay may have relative cable,
    trigger, electronics, or bin alignment offsets. A small timing mismatch can
    bias tau, especially for short lifetimes.
    """

    shifted = np.interp(
        sample_time_ns - float(t_shift_ns),
        sample_time_ns,
        irf_on_sample_axis,
        left=0.0,
        right=0.0,
    )

    area = float(np.sum(shifted))
    if area > 0:
        shifted = shifted / area
    return shifted


def fluorescence_model_single_exp(
    sample_time_ns: np.ndarray,
    amplitude: float,
    tau_ns: float,
) -> np.ndarray:
    """Single-exponential fluorescence decay starting at t = 0."""

    if amplitude < 0:
        raise ValueError("amplitude must be non-negative.")
    if tau_ns <= 0:
        raise ValueError("tau_ns must be positive.")

    t = np.asarray(sample_time_ns, dtype=float) - float(sample_time_ns[0])
    return float(amplitude) * np.exp(-t / float(tau_ns))


def reconvolution_model(
    params: np.ndarray,
    sample_time_ns: np.ndarray,
    irf_on_sample_axis: np.ndarray,
) -> np.ndarray:
    """Build the IRF reconvolution model.

    The sample decay measured by TCSPC is the true fluorescence decay blurred
    by the IRF. Direct mathematical deconvolution is usually not recommended
    because photon-counting noise and finite bandwidth can be strongly
    amplified. Iterative reconvolution instead proposes a physical fluorescence
    model, convolves it with the measured IRF, and optimizes parameters against
    the observed data.
    """

    amplitude, tau_ns, background, t_shift_ns = params
    irf_shifted = shift_irf(sample_time_ns, irf_on_sample_axis, t_shift_ns)
    fluorescence = fluorescence_model_single_exp(sample_time_ns, amplitude, tau_ns)

    convolved = fftconvolve(irf_shifted, fluorescence, mode="full")
    convolved = convolved[: len(sample_time_ns)]
    return convolved + float(background)


def residual_function(
    params: np.ndarray,
    sample_time_ns: np.ndarray,
    sample_counts: np.ndarray,
    irf_on_sample_axis: np.ndarray,
    ignore_bins: int,
    use_poisson_weights: bool,
) -> np.ndarray:
    """Return residuals in the fitting region only.

    TCSPC counts approximately follow Poisson statistics, where variance is
    close to the observed count level. Poisson weighting uses the original
    fitting convention, (fit - sample) / sqrt(sample + 1), avoiding division
    by zero while accounting for count noise.

    The first bins can be ignored to avoid initial artifacts. The time axis is
    not reset after ignoring because peak times, t_shift, and lifetime plots
    must stay in the original physical time coordinates.
    """

    model = reconvolution_model(params, sample_time_ns, irf_on_sample_axis)
    data_region = sample_counts[ignore_bins:]
    model_region = model[ignore_bins:]

    residual = model_region - data_region
    if use_poisson_weights:
        residual = residual / np.sqrt(data_region + 1.0)
    return residual


def calculate_reduced_chi_square(residuals: np.ndarray, n_params: int) -> float:
    dof = int(len(residuals) - n_params)
    if dof <= 0:
        raise ValueError("Not enough fitting points to calculate reduced chi-square.")
    return float(np.sum(np.square(residuals)) / dof)


def _warn_if_near_boundary(
    name: str,
    value: float,
    bounds: Tuple[float, float],
    unit: str,
) -> None:
    lower, upper = bounds
    if not np.isfinite(lower) or not np.isfinite(upper):
        return
    span = upper - lower
    tolerance = max(1e-9, span * 1e-3)
    if abs(value - lower) <= tolerance:
        print(f"WARNING: fitted {name} is near the lower boundary ({lower} {unit}).")
    if abs(value - upper) <= tolerance:
        print(f"WARNING: fitted {name} is near the upper boundary ({upper} {unit}).")


def fit_reconvolution(
    sample_time_ns: np.ndarray,
    sample_counts: np.ndarray,
    irf_on_sample_axis: np.ndarray,
    ignore_bins: int,
    t_shift_bounds: Tuple[float, float] = t_shift_bounds_ns,
    fit_label: str = "final shift",
) -> FitResult:
    """Fit A, tau, B, and t_shift with bounded least-squares."""

    sample_time_ns, sample_counts = _validate_decay_arrays(
        sample_time_ns,
        sample_counts,
        "sample fitting",
    )
    if np.all(sample_counts == 0):
        raise ValueError("Sample counts are all zero.")
    if ignore_bins < 0 or ignore_bins >= len(sample_counts):
        raise ValueError("Ignoring the initial region leaves no fitting data.")

    fit_counts = sample_counts[ignore_bins:]
    tail_bins = max(3, int(len(fit_counts) * 0.1))

    a0 = float(np.max(fit_counts)) if A_init is None else float(A_init)
    b0 = float(np.median(fit_counts[-tail_bins:])) if B_init is None else float(B_init)
    p0 = np.array([max(a0, 1.0), float(tau_init_ns), max(b0, 0.0), float(t_shift_init_ns)])

    lower_bounds = np.array([0.0, float(tau_bounds_ns[0]), 0.0, float(t_shift_bounds[0])])
    upper_bounds = np.array([np.inf, float(tau_bounds_ns[1]), np.inf, float(t_shift_bounds[1])])
    p0 = np.minimum(np.maximum(p0, lower_bounds), upper_bounds)

    try:
        result = least_squares(
            residual_function,
            p0,
            bounds=(lower_bounds, upper_bounds),
            args=(
                sample_time_ns,
                sample_counts,
                irf_on_sample_axis,
                ignore_bins,
                use_poisson_weighting,
            ),
            method="trf",
            max_nfev=5000,
            x_scale="jac",
        )
    except Exception as exc:
        raise RuntimeError(f"Reconvolution fitting failed: {exc}") from exc

    if not result.success:
        raise RuntimeError(f"Reconvolution fitting failed: {result.message}")

    model = reconvolution_model(result.x, sample_time_ns, irf_on_sample_axis)
    residuals = residual_function(
        result.x,
        sample_time_ns,
        sample_counts,
        irf_on_sample_axis,
        ignore_bins,
        use_poisson_weighting,
    )
    reduced_chi_square = calculate_reduced_chi_square(residuals, n_params=4)

    fit = FitResult(
        amplitude=float(result.x[0]),
        tau_ns=float(result.x[1]),
        background=float(result.x[2]),
        t_shift_ns=float(result.x[3]),
        reduced_chi_square=reduced_chi_square,
        model_counts=model,
        residuals=residuals,
        success=bool(result.success),
        message=str(result.message),
    )

    _warn_if_near_boundary("tau", fit.tau_ns, tau_bounds_ns, "ns")
    _warn_if_near_boundary(f"t_shift ({fit_label})", fit.t_shift_ns, t_shift_bounds, "ns")
    return fit


# =========================
# Reconvolution plotting
# =========================


def _shade_ignored_and_fit_region(ax: Any, sample_time_ns: np.ndarray, ignore_bins: int) -> None:
    analysis_start = float(sample_time_ns[ignore_bins])
    if ignore_bins > 0:
        ax.axvspan(
            float(sample_time_ns[0]),
            analysis_start,
            color="0.75",
            alpha=0.35,
            label="ignored first 1/10",
        )
    ax.axvspan(
        analysis_start,
        float(sample_time_ns[-1]),
        color="tab:blue",
        alpha=0.05,
        label="fitting region",
    )
    ax.axvline(analysis_start, color="0.35", linestyle="--", linewidth=1.0)


def plot_reconvolution_results(
    sample_time_ns: np.ndarray,
    sample_counts: np.ndarray,
    irf_on_sample_axis: np.ndarray,
    fit: FitResult,
    ignore_bins: int,
    output_directory: str | os.PathLike[str],
) -> None:
    """Save linear fit, log fit, residuals, and IRF/sample comparison plots."""

    try:
        import matplotlib.pyplot as plt

        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        irf_shifted = shift_irf(sample_time_ns, irf_on_sample_axis, fit.t_shift_ns)
        irf_scaled = (
            irf_shifted / np.max(irf_shifted) * np.max(sample_counts)
            if np.max(irf_shifted) > 0
            else irf_shifted
        )
        plot_time_ns, sample_plot_counts, plot_ignore_bins = ignore_initial_data_for_plot(
            sample_time_ns,
            sample_counts,
            fraction=ignore_fraction,
            keep_time_axis=keep_original_time_axis,
            label="reconvolution plots",
            print_summary=False,
        )
        model_plot_counts = fit.model_counts[plot_ignore_bins:]
        irf_scaled_plot = irf_scaled[plot_ignore_bins:]

        for log_y, filename in (
            (False, "reconvolution_fit_linear.png"),
            (True, "reconvolution_fit_log.png"),
        ):
            fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
            if log_y:
                data_mask = sample_plot_counts > 0
                model_mask = model_plot_counts > 0
                irf_mask = irf_scaled_plot > 0
                ax.plot(plot_time_ns[data_mask], sample_plot_counts[data_mask], ".", ms=2.5, label="sample data")
                ax.plot(plot_time_ns[model_mask], model_plot_counts[model_mask], "-", lw=1.4, label="fit model")
                ax.plot(plot_time_ns[irf_mask], irf_scaled_plot[irf_mask], "--", lw=1.0, label="scaled shifted IRF")
                ax.set_yscale("log")
            else:
                ax.plot(plot_time_ns, sample_plot_counts, ".", ms=2.5, label="sample data")
                ax.plot(plot_time_ns, model_plot_counts, "-", lw=1.4, label="fit model")
                ax.plot(plot_time_ns, irf_scaled_plot, "--", lw=1.0, label="scaled shifted IRF")

            ax.set_xlabel("time / ns")
            ax.set_ylabel("counts")
            ax.set_title(
                f"IRF reconvolution fit: tau = {fit.tau_ns:.4g} ns, "
                f"t_shift = {fit.t_shift_ns:.4g} ns"
            )
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(loc="best", fontsize=8)
            fig.tight_layout()
            fig.savefig(output_directory / filename)
            plt.close(fig)

        residual_time = sample_time_ns[ignore_bins:].copy()
        if not keep_original_time_axis:
            residual_time = residual_time - residual_time[0]

        fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
        ax.plot(residual_time, fit.residuals, ".", ms=2.5)
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_xlabel("time / ns")
        ax.set_ylabel("weighted residual" if use_poisson_weighting else "residual")
        ax.set_title("Reconvolution fit residuals")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_directory / "reconvolution_residuals.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
        sample_scaled = sample_counts / np.max(sample_counts) if np.max(sample_counts) > 0 else sample_counts
        irf_compare = irf_shifted / np.max(irf_shifted) if np.max(irf_shifted) > 0 else irf_shifted
        ax.plot(plot_time_ns, sample_scaled[plot_ignore_bins:], label="sample decay, normalized")
        ax.plot(plot_time_ns, irf_compare[plot_ignore_bins:], label="shifted IRF, normalized")
        ax.set_xlabel("time / ns")
        ax.set_ylabel("normalized counts")
        ax.set_title("IRF and sample comparison")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(output_directory / "IRF_and_sample_comparison.png")
        plt.close(fig)
    except Exception as exc:
        raise RuntimeError(f"Failed to save reconvolution plots: {exc}") from exc


def plot_reconvolution_lifetime_annotated(
    time_ns: np.ndarray,
    sample_counts: np.ndarray,
    fitted_model: np.ndarray,
    irf_counts: Optional[np.ndarray] = None,
    tau_fit: Optional[float] = None,
    A_fit: Optional[float] = None,
    B_fit: Optional[float] = None,
    t_shift_fit: Optional[float] = None,
    ignore_fraction: float = 0.1,
    plot_only_analysis_region: bool = True,
    output_prefix: str | os.PathLike[str] = "reconvolution_lifetime_annotated",
) -> Tuple[Path, Path, Path]:
    """
    Save standalone lifetime-annotated reconvolution fit plots.

    This figure is intended as the final presentation plot for IRF
    reconvolution fitting. The lifetime tau shown in the annotation comes from
    the least_squares fitted tau_fit parameter, not from a new fit.

    The scaled IRF is only a visual timing reference. It is not used for any new
    fitting inside this plotting function.

    If the first 10% is hidden, the time axis is still not reset. Keeping the
    original time axis makes the plotted tau, t_shift, fit region, and CSV bin
    coordinates consistent with the rest of the analysis.
    """

    try:
        import matplotlib.pyplot as plt

        time_ns, sample_counts = _validate_decay_arrays(
            time_ns,
            sample_counts,
            "annotated lifetime plot data",
        )
        fitted_model = np.asarray(fitted_model, dtype=float)
        if fitted_model.shape != sample_counts.shape:
            raise ValueError("fitted_model must have the same length as sample_counts.")
        if np.any(~np.isfinite(fitted_model)):
            raise ValueError("fitted_model contains NaN or infinite values.")

        if irf_counts is not None:
            irf_counts = np.asarray(irf_counts, dtype=float)
            if irf_counts.shape != sample_counts.shape:
                raise ValueError("irf_counts must have the same length as sample_counts.")
            if np.any(~np.isfinite(irf_counts)):
                raise ValueError("irf_counts contains NaN or infinite values.")

        if not (0.0 <= ignore_fraction < 1.0):
            raise ValueError("ignore_fraction must be >= 0 and < 1.")

        ignore_bins = int(len(time_ns) * ignore_fraction)
        if ignore_bins >= len(time_ns):
            raise ValueError("Ignoring the initial region leaves no data to plot.")

        if plot_only_analysis_region:
            plot_slice = slice(ignore_bins, None)
        else:
            plot_slice = slice(None)

        time_plot = time_ns[plot_slice]
        sample_plot = sample_counts[plot_slice]
        model_plot = fitted_model[plot_slice]

        irf_plot = None
        if irf_counts is not None:
            irf_plot_full = irf_counts.copy()
            if np.max(irf_plot_full) > 0 and np.max(sample_counts) > 0:
                irf_plot_full = irf_plot_full / np.max(irf_plot_full) * np.max(sample_counts)
            irf_plot = irf_plot_full[plot_slice]

        annotation_lines = []
        if tau_fit is not None:
            annotation_lines.append(f"Lifetime tau = {tau_fit:.3f} ns")
        if A_fit is not None:
            annotation_lines.append(f"A = {A_fit:.2g}")
        if B_fit is not None:
            annotation_lines.append(f"B = {B_fit:.2g}")
        if t_shift_fit is not None:
            annotation_lines.append(f"t_shift = {t_shift_fit:.3f} ns")
        annotation_text = "\n".join(annotation_lines) if annotation_lines else "Lifetime fit"

        prefix = Path(output_prefix)
        if prefix.suffix.lower() == ".png":
            prefix = prefix.with_suffix("")
        linear_path = prefix.with_name(prefix.name + "_linear.png")
        log_path = prefix.with_name(prefix.name + "_log.png")
        base_path = prefix.with_suffix(".png")

        for log_y, path in ((False, linear_path), (True, log_path)):
            fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

            if log_y:
                data_mask = sample_plot > 0
                model_mask = model_plot > 0
                if not np.any(data_mask):
                    raise ValueError("Cannot make annotated log plot: sample counts are all zero.")
                ax.plot(
                    time_plot[data_mask],
                    sample_plot[data_mask],
                    ".",
                    markersize=2.8,
                    alpha=0.75,
                    label="Experimental decay",
                )
                if np.any(model_mask):
                    ax.plot(
                        time_plot[model_mask],
                        model_plot[model_mask],
                        "-",
                        linewidth=2.0,
                        label="Reconvolution fit",
                    )
                if irf_plot is not None:
                    irf_mask = irf_plot > 0
                    if np.any(irf_mask):
                        ax.plot(
                            time_plot[irf_mask],
                            irf_plot[irf_mask],
                            "--",
                            linewidth=1.3,
                            label="Scaled IRF",
                        )
                ax.set_yscale("log")
            else:
                ax.plot(
                    time_plot,
                    sample_plot,
                    ".",
                    markersize=2.8,
                    alpha=0.75,
                    label="Experimental decay",
                )
                ax.plot(
                    time_plot,
                    model_plot,
                    "-",
                    linewidth=2.0,
                    label="Reconvolution fit",
                )
                if irf_plot is not None:
                    ax.plot(time_plot, irf_plot, "--", linewidth=1.3, label="Scaled IRF")

            if not plot_only_analysis_region and ignore_bins > 0:
                ax.axvspan(
                    float(time_ns[0]),
                    float(time_ns[ignore_bins]),
                    color="0.75",
                    alpha=0.35,
                    label="ignored first 10%",
                )

            ax.text(
                0.60,
                0.92,
                annotation_text,
                transform=ax.transAxes,
                fontsize=12,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
            )
            ax.set_xlabel("time / ns", fontsize=12)
            ax.set_ylabel("counts", fontsize=12)
            ax.set_title("IRF Reconvolution Fit", fontsize=14)
            ax.tick_params(labelsize=10)
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(loc="best", fontsize=9)
            fig.tight_layout()
            fig.savefig(path)
            if not log_y:
                fig.savefig(base_path)
            plt.close(fig)

        print("\nSaved annotated reconvolution lifetime plot:")
        print(linear_path)
        print(log_path)
        return linear_path, log_path, base_path
    except Exception as exc:
        raise RuntimeError(f"Failed to save annotated lifetime plot: {exc}") from exc


def plot_reconvolution_fit_curve_only(
    time_ns: np.ndarray,
    fitted_model: np.ndarray,
    tau_fit: Optional[float] = None,
    ignore_fraction: float = 0.1,
    plot_only_analysis_region: bool = True,
    output_path: str | os.PathLike[str] = "reconvolution_fit_curve_only.png",
) -> Path:
    """
    Save a clean figure containing only the fitted reconvolution model curve.

    This plot intentionally omits experimental data, scaled IRF, and residuals.
    The lifetime annotation is the tau value fitted earlier by least_squares,
    not a new fit. If the analysis region is plotted, the original time axis is
    kept.
    """

    try:
        import matplotlib.pyplot as plt

        time_ns = np.asarray(time_ns, dtype=float)
        fitted_model = np.asarray(fitted_model, dtype=float)
        if time_ns.ndim != 1 or fitted_model.ndim != 1:
            raise ValueError("time_ns and fitted_model must be 1-dimensional arrays.")
        if len(time_ns) != len(fitted_model):
            raise ValueError("time_ns and fitted_model must have the same length.")
        if len(time_ns) == 0:
            raise ValueError("No fitted model data to plot.")
        if np.any(~np.isfinite(time_ns)) or np.any(~np.isfinite(fitted_model)):
            raise ValueError("time_ns or fitted_model contains NaN or infinite values.")
        if not (0.0 <= ignore_fraction < 1.0):
            raise ValueError("ignore_fraction must be >= 0 and < 1.")

        ignore_bins = int(len(time_ns) * ignore_fraction)
        if ignore_bins >= len(time_ns):
            raise ValueError("Ignoring the initial region leaves no fitted curve to plot.")

        if plot_only_analysis_region:
            time_plot = time_ns[ignore_bins:]
            model_plot = fitted_model[ignore_bins:]
        else:
            time_plot = time_ns
            model_plot = fitted_model

        output_path = Path(output_path)
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        ax.plot(time_plot, model_plot, color="tab:red", linewidth=2.2)
        if tau_fit is not None:
            ax.text(
                0.62,
                0.90,
                f"Lifetime tau = {float(tau_fit):.3f} ns",
                transform=ax.transAxes,
                fontsize=12,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
            )
        ax.set_xlabel("time / ns", fontsize=12)
        ax.set_ylabel("counts", fontsize=12)
        ax.set_title("Reconvolution Fit Curve", fontsize=14)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)

        print(f"Saved reconvolution fit curve only plot: {output_path}")
        return output_path
    except Exception as exc:
        raise RuntimeError(f"Failed to save reconvolution fit curve only plot: {exc}") from exc


def add_annotation_box(ax: Any, text: str, loc: str = "upper right") -> None:
    """Add a semi-transparent annotation box to a matplotlib axes."""

    if loc == "upper left":
        x, y, ha = 0.03, 0.96, "left"
    else:
        x, y, ha = 0.97, 0.96, "right"

    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=10.5,
        verticalalignment="top",
        horizontalalignment=ha,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
    )


def get_analysis_region(
    time_ns: np.ndarray,
    counts: np.ndarray,
    ignore_fraction: float,
    label: str = "decay",
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return only the post-ignore analysis region without resetting time.

    These final figures are for FLIM/TCSPC reconvolution fitting presentation.
    The first 10% of bins is hidden in plots to avoid early artifacts, but the
    original time axis is preserved so all times remain comparable to the raw
    decay, the fit, and the reported t_shift.
    """

    time_ns, counts = _validate_decay_arrays(time_ns, counts, label)
    if not (0.0 <= ignore_fraction < 1.0):
        raise ValueError("ignore_fraction must be >= 0 and < 1.")

    ignore_bins = int(len(time_ns) * ignore_fraction)
    if ignore_bins >= len(time_ns):
        raise ValueError(f"{label}: ignoring the initial region leaves no data.")

    return time_ns[ignore_bins:], counts[ignore_bins:], ignore_bins


def _save_annotated_decay_plot(
    time_ns: np.ndarray,
    counts: np.ndarray,
    title: str,
    label: str,
    annotation_text: str,
    output_path: Path,
    log_y: bool = False,
    extra_artists: Optional[Any] = None,
) -> None:
    """Shared helper for annotated decay plots."""

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    if log_y:
        mask = counts > 0
        if not np.any(mask):
            raise ValueError(f"{title}: cannot make log plot because all plotted counts are zero.")
        ax.plot(time_ns[mask], counts[mask], linewidth=1.2, label=label)
        ax.set_yscale("log")
    else:
        ax.plot(time_ns, counts, linewidth=1.2, label=label)

    if extra_artists is not None:
        extra_artists(ax)

    add_annotation_box(ax, annotation_text, loc="upper right")
    ax.set_xlabel("time / ns", fontsize=12)
    ax.set_ylabel("counts", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def calculate_rise_time_10_90(
    time_ns: np.ndarray,
    counts: np.ndarray,
    label: str,
) -> float:
    """Approximate 10-90% rise time on the leading edge before the peak."""

    time_ns, counts = _validate_decay_arrays(time_ns, counts, label)
    peak_index = int(np.argmax(counts))
    if peak_index < 2:
        raise ValueError(f"{label}: peak is too close to the start for rise-time analysis.")

    leading_counts = counts[: peak_index + 1]
    leading_time = time_ns[: peak_index + 1]
    baseline = float(np.min(leading_counts))
    peak_value = float(leading_counts[-1])
    amplitude = peak_value - baseline
    if amplitude <= 0:
        raise ValueError(f"{label}: peak is not above baseline for rise-time analysis.")

    level_10 = baseline + 0.10 * amplitude
    level_90 = baseline + 0.90 * amplitude

    def find_crossing(level: float) -> float:
        for i in range(1, len(leading_counts)):
            y1 = float(leading_counts[i - 1])
            y2 = float(leading_counts[i])
            if _segment_crosses_level(y1, y2, level):
                return interpolate_crossing_time(
                    leading_time[i - 1],
                    y1,
                    leading_time[i],
                    y2,
                    level,
                )
        raise ValueError(f"{label}: could not find {level:.3g} rise crossing.")

    t10 = find_crossing(level_10)
    t90 = find_crossing(level_90)
    rise_time = float(t90 - t10)
    if rise_time <= 0:
        raise ValueError(f"{label}: calculated 10-90% rise time is not positive.")
    return rise_time


def calculate_residual_diagnostics(
    sample_time_ns: np.ndarray,
    sample_counts: np.ndarray,
    fit: FitResult,
    ignore_bins: int,
    sample_peak_time_ns: float,
    raw_irf_peak_time_ns: float,
    shifted_irf_peak_time_ns: float,
) -> Dict[str, Any]:
    """Calculate raw and weighted residual arrays and peak-region diagnostics."""

    sample_time_ns, sample_counts = _validate_decay_arrays(
        sample_time_ns,
        sample_counts,
        "residual diagnostics",
    )
    model_counts = np.asarray(fit.model_counts, dtype=float)
    if model_counts.shape != sample_counts.shape:
        raise ValueError("fit.model_counts must have the same length as sample_counts.")
    if ignore_bins < 0 or ignore_bins >= len(sample_counts):
        raise ValueError("ignore_bins is outside the sample decay curve.")

    residual_time = sample_time_ns[ignore_bins:]
    data_region = sample_counts[ignore_bins:]
    model_region = model_counts[ignore_bins:]

    # For diagnostic plots, raw residual is defined as data - fit.
    raw_residual = data_region - model_region

    # Weighted residual uses the fitted model as the variance estimate. This is
    # complementary to the fitting residual and makes peak-region structures
    # easier to inspect without changing the fitted result.
    epsilon = 1.0
    weighted_residual = raw_residual / np.sqrt(np.maximum(model_region, 0.0) + epsilon)

    max_weighted_index = int(np.argmax(weighted_residual))
    min_weighted_index = int(np.argmin(weighted_residual))
    max_raw_index = int(np.argmax(raw_residual))
    min_raw_index = int(np.argmin(raw_residual))
    fit_peak_region_index = int(np.argmax(model_region))
    fit_peak_index = ignore_bins + fit_peak_region_index
    fit_peak_time = float(sample_time_ns[fit_peak_index])

    dt = _bin_width_ns(sample_time_ns, "sample residual diagnostics")
    peak_overlap_window_ns = max(0.5, 20.0 * dt)
    residual_extreme_times = (
        float(residual_time[max_weighted_index]),
        float(residual_time[min_weighted_index]),
    )
    overlaps_sample_peak = any(
        abs(t - sample_peak_time_ns) <= peak_overlap_window_ns
        for t in residual_extreme_times
    )
    overlaps_shifted_irf_peak = any(
        abs(t - shifted_irf_peak_time_ns) <= peak_overlap_window_ns
        for t in residual_extreme_times
    )

    print("\nResidual diagnostics summary")
    print(f"sample peak time = {sample_peak_time_ns:.6f} ns")
    print(f"raw IRF peak time = {raw_irf_peak_time_ns:.6f} ns")
    print(f"shifted IRF peak time = {shifted_irf_peak_time_ns:.6f} ns")
    print(f"fit peak time = {fit_peak_time:.6f} ns")
    print(f"sample-fit peak shift = {sample_peak_time_ns - fit_peak_time:.6f} ns")
    print(
        "max weighted residual = "
        f"{float(weighted_residual[max_weighted_index]):.6f} "
        f"at {float(residual_time[max_weighted_index]):.6f} ns"
    )
    print(
        "min weighted residual = "
        f"{float(weighted_residual[min_weighted_index]):.6f} "
        f"at {float(residual_time[min_weighted_index]):.6f} ns"
    )
    print(f"overlap with sample peak region: {'yes' if overlaps_sample_peak else 'no'}")
    print(f"overlap with shifted IRF peak region: {'yes' if overlaps_shifted_irf_peak else 'no'}")
    if overlaps_sample_peak or overlaps_shifted_irf_peak:
        print(
            "warning: residual structure overlaps with peak region, possible "
            "time shift / IRF mismatch"
        )

    return {
        "residual_time": residual_time,
        "raw_residual": raw_residual,
        "weighted_residual": weighted_residual,
        "max_weighted_index": max_weighted_index,
        "min_weighted_index": min_weighted_index,
        "max_raw_index": max_raw_index,
        "min_raw_index": min_raw_index,
        "max_weighted_time": float(residual_time[max_weighted_index]),
        "min_weighted_time": float(residual_time[min_weighted_index]),
        "max_raw_time": float(residual_time[max_raw_index]),
        "min_raw_time": float(residual_time[min_raw_index]),
        "fit_peak_index": fit_peak_index,
        "fit_peak_time": fit_peak_time,
        "sample_fit_peak_shift": float(sample_peak_time_ns - fit_peak_time),
        "peak_overlap_window_ns": peak_overlap_window_ns,
        "overlaps_sample_peak": overlaps_sample_peak,
        "overlaps_shifted_irf_peak": overlaps_shifted_irf_peak,
    }


def plot_all_annotated_outputs(
    sample_time_ns: np.ndarray,
    sample_counts: np.ndarray,
    irf_time_ns: np.ndarray,
    irf_counts: np.ndarray,
    irf_corrected: np.ndarray,
    irf_fwhm: FWHMResult,
    irf_on_sample_axis: np.ndarray,
    fit: FitResult,
    ignore_fraction: float,
    output_directory: str | os.PathLike[str],
) -> None:
    """Generate the final annotated figures requested for reporting.

    Annotation lifetime values come from fitted fit.tau_ns. IRF FWHM values
    come from linear-interpolated half-maximum crossings. The scaled shifted
    IRF is only for visual timing comparison and is not used for a new fit.
    Residuals and peak-region diagnostics are calculated only over the fitting
    region. The fitting IRF uses area normalization; peak normalization is used
    only for visual comparison curves.
    """

    try:
        import matplotlib.pyplot as plt

        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        sample_time_plot, sample_counts_plot, sample_ignore_bins = get_analysis_region(
            sample_time_ns,
            sample_counts,
            ignore_fraction,
            label="sample decay",
        )
        irf_time_plot, irf_corrected_plot, irf_ignore_bins = get_analysis_region(
            irf_time_ns,
            irf_corrected,
            ignore_fraction,
            label="IRF corrected decay",
        )

        sample_peak_analysis_index = int(np.argmax(sample_counts_plot))
        sample_peak_time = float(sample_time_plot[sample_peak_analysis_index])
        sample_peak_counts = float(sample_counts_plot[sample_peak_analysis_index])
        analysis_start = float(sample_time_plot[0])
        ignored_percent = ignore_fraction * 100.0

        sample_annotation = (
            f"Sample peak time = {sample_peak_time:.3f} ns\n"
            f"Sample peak counts = {sample_peak_counts:.0f}\n"
            f"Ignored fraction = {ignored_percent:.0f}%\n"
            f"Analysis start = {analysis_start:.3f} ns"
        )

        _save_annotated_decay_plot(
            sample_time_plot,
            sample_counts_plot,
            "Sample decay - linear scale",
            "Sample decay",
            sample_annotation,
            output_directory / "sample_linear.png",
            log_y=False,
        )
        _save_annotated_decay_plot(
            sample_time_plot,
            sample_counts_plot,
            "Sample decay - log scale",
            "Sample decay",
            sample_annotation,
            output_directory / "sample_log.png",
            log_y=True,
        )

        irf_annotation = (
            f"IRF peak time = {irf_fwhm.peak_time_ns:.3f} ns\n"
            f"IRF peak counts = {irf_fwhm.peak_counts:.0f}\n"
            f"IRF FWHM = {irf_fwhm.fwhm_ns:.3f} ns\n"
            f"IRF HW = {irf_fwhm.hw_ns:.3f} ns\n"
            f"IRF baseline = {irf_fwhm.baseline:.3g}\n"
            f"Fitting IRF norm = area"
        )

        def draw_irf_fwhm_markers(ax: Any) -> None:
            ax.axvline(irf_fwhm.peak_time_ns, color="tab:red", linestyle="--", linewidth=1.1, label="IRF peak")
            ax.axhline(irf_fwhm.half_max, color="tab:orange", linestyle="--", linewidth=1.1, label="half maximum")
            ax.axvline(irf_fwhm.left_time_ns, color="tab:green", linestyle=":", linewidth=1.1, label="left crossing")
            ax.axvline(irf_fwhm.right_time_ns, color="tab:purple", linestyle=":", linewidth=1.1, label="right crossing")

        _save_annotated_decay_plot(
            irf_time_plot,
            irf_corrected_plot,
            "IRF - linear scale",
            "IRF",
            irf_annotation,
            output_directory / "IRF_linear.png",
            log_y=False,
            extra_artists=draw_irf_fwhm_markers,
        )
        _save_annotated_decay_plot(
            irf_time_plot,
            irf_corrected_plot,
            "IRF - log scale",
            "IRF",
            irf_annotation,
            output_directory / "IRF_log.png",
            log_y=True,
            extra_artists=draw_irf_fwhm_markers,
        )

        shifted_irf = shift_irf(sample_time_ns, irf_on_sample_axis, fit.t_shift_ns)
        shifted_irf_peak_index = int(np.argmax(shifted_irf))
        shifted_irf_peak_time = float(sample_time_ns[shifted_irf_peak_index])
        raw_irf_peak_time = float(irf_fwhm.peak_time_ns)
        raw_irf_on_sample_peak_index = int(np.argmax(irf_on_sample_axis))
        raw_irf_on_sample_peak_time = float(sample_time_ns[raw_irf_on_sample_peak_index])

        if raw_irf_peak_time > sample_peak_time:
            print(
                "WARNING: raw IRF peak is later than sample peak. "
                "Raw IRF/sample time axes may not be aligned."
            )
        if shifted_irf_peak_time > sample_peak_time:
            print(
                "WARNING: shifted IRF peak is later than sample peak. Check "
                "time-shift sign convention or IRF alignment."
            )
        if abs(fit.t_shift_ns) >= 0.5:
            print(
                "WARNING: fitted t_shift is large. Fit may be compensating for "
                "wrong IRF alignment."
            )

        model_plot = fit.model_counts[sample_ignore_bins:]
        diagnostics = calculate_residual_diagnostics(
            sample_time_ns=sample_time_ns,
            sample_counts=sample_counts,
            fit=fit,
            ignore_bins=sample_ignore_bins,
            sample_peak_time_ns=sample_peak_time,
            raw_irf_peak_time_ns=raw_irf_peak_time,
            shifted_irf_peak_time_ns=shifted_irf_peak_time,
        )
        try:
            sample_rise_time_ns = calculate_rise_time_10_90(
                sample_time_plot,
                sample_counts_plot,
                "sample 10-90 rise time",
            )
        except Exception as exc:
            sample_rise_time_ns = float("nan")
            print(f"WARNING: could not calculate sample 10-90% rise time: {exc}")
        try:
            fit_rise_time_ns = calculate_rise_time_10_90(
                sample_time_plot,
                model_plot,
                "fit 10-90 rise time",
            )
        except Exception as exc:
            fit_rise_time_ns = float("nan")
            print(f"WARNING: could not calculate fit 10-90% rise time: {exc}")
        print(f"IRF FWHM = {irf_fwhm.fwhm_ns:.6f} ns")
        print(f"sample 10-90% rise time = {sample_rise_time_ns:.6f} ns")
        print(f"fit 10-90% rise time = {fit_rise_time_ns:.6f} ns")
        if (
            np.isfinite(sample_rise_time_ns)
            and np.isfinite(fit_rise_time_ns)
            and fit_rise_time_ns > sample_rise_time_ns + 0.25
            and irf_fwhm.fwhm_ns >= sample_rise_time_ns
        ):
            print(
                "WARNING: IRF may be too broad or mismatched; reconvolution fit "
                "is over-smoothed near the peak."
            )
        fit_annotation = (
            f"Lifetime \u03c4 = {fit.tau_ns:.3f} ns\n"
            f"Amplitude A = {fit.amplitude:.3g}\n"
            f"Background B = {fit.background:.3g}\n"
            f"t_shift = {fit.t_shift_ns:.3f} ns\n"
            f"Reduced chi-square = {fit.reduced_chi_square:.3g}\n"
            f"IRF norm = area"
        )

        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        ax.plot(sample_time_plot, model_plot, color="tab:red", linewidth=2.1, label="Reconvolution fit")
        add_annotation_box(ax, fit_annotation, loc="upper right")
        ax.set_xlabel("time / ns", fontsize=12)
        ax.set_ylabel("counts", fontsize=12)
        ax.set_title("Reconvolution fit curve only", fontsize=14)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(output_directory / "reconvolution_fit_curve_only.png")
        plt.close(fig)

        residual_time = diagnostics["residual_time"]
        raw_residual = diagnostics["raw_residual"]
        weighted_residual = diagnostics["weighted_residual"]
        overlap_text = (
            "yes"
            if diagnostics["overlaps_sample_peak"] or diagnostics["overlaps_shifted_irf_peak"]
            else "no"
        )

        raw_residual_annotation = (
            f"Lifetime \u03c4 = {fit.tau_ns:.3f} ns\n"
            f"Reduced chi-square = {fit.reduced_chi_square:.3g}\n"
            f"Residual = sample - fit\n"
            f"Sample peak = {sample_peak_time:.3f} ns\n"
            f"Raw IRF peak = {raw_irf_peak_time:.3f} ns\n"
            f"Shifted IRF peak = {shifted_irf_peak_time:.3f} ns\n"
            f"Max raw = {float(raw_residual[diagnostics['max_raw_index']]):.3g} at {diagnostics['max_raw_time']:.3f} ns\n"
            f"Min raw = {float(raw_residual[diagnostics['min_raw_index']]):.3g} at {diagnostics['min_raw_time']:.3f} ns\n"
            f"Peak overlap = {overlap_text}"
        )
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        ax.plot(residual_time, raw_residual, ".", markersize=2.8, label="Raw residuals")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="y = 0")
        ax.axvline(sample_peak_time, color="tab:purple", linestyle=":", linewidth=1.1, label="sample peak")
        ax.axvline(raw_irf_peak_time, color="tab:red", linestyle=":", linewidth=1.1, label="raw IRF peak")
        ax.axvline(shifted_irf_peak_time, color="tab:brown", linestyle="-.", linewidth=1.1, label="shifted IRF peak")
        ax.axvline(diagnostics["max_raw_time"], color="tab:green", linestyle="--", linewidth=1.0, label="max raw")
        ax.axvline(diagnostics["min_raw_time"], color="tab:orange", linestyle="--", linewidth=1.0, label="min raw")
        add_annotation_box(ax, raw_residual_annotation, loc="upper right")
        ax.set_xlabel("time / ns", fontsize=12)
        ax.set_ylabel("raw residual: sample - fit", fontsize=12)
        ax.set_title("Reconvolution raw residuals", fontsize=14)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(output_directory / "reconvolution_residuals_raw.png")
        plt.close(fig)

        weighted_residual_annotation = (
            f"Lifetime \u03c4 = {fit.tau_ns:.3f} ns\n"
            f"Reduced chi-square = {fit.reduced_chi_square:.3g}\n"
            f"Weighting = sqrt(fit + 1)\n"
            f"Fitted t_shift = {fit.t_shift_ns:.3f} ns\n"
            f"Sample peak = {sample_peak_time:.3f} ns\n"
            f"Shifted IRF peak = {shifted_irf_peak_time:.3f} ns\n"
            f"Max weighted = {float(weighted_residual[diagnostics['max_weighted_index']]):.3g} "
            f"at {diagnostics['max_weighted_time']:.3f} ns\n"
            f"Min weighted = {float(weighted_residual[diagnostics['min_weighted_index']]):.3g} "
            f"at {diagnostics['min_weighted_time']:.3f} ns\n"
            f"Peak overlap = {overlap_text}"
        )
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        ax.plot(residual_time, weighted_residual, ".", markersize=2.8, label="Weighted residuals")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="y = 0")
        for level in (2.0, -2.0):
            ax.axhline(level, color="0.55", linestyle="--", linewidth=0.9)
        for level in (3.0, -3.0):
            ax.axhline(level, color="0.75", linestyle="--", linewidth=0.9)
        ax.axvline(sample_peak_time, color="tab:purple", linestyle=":", linewidth=1.1, label="sample peak")
        ax.axvline(raw_irf_peak_time, color="tab:red", linestyle=":", linewidth=1.1, label="raw IRF peak")
        ax.axvline(shifted_irf_peak_time, color="tab:brown", linestyle="-.", linewidth=1.1, label="shifted IRF peak")
        ax.axvline(diagnostics["max_weighted_time"], color="tab:green", linestyle="--", linewidth=1.0, label="max weighted")
        ax.axvline(diagnostics["min_weighted_time"], color="tab:orange", linestyle="--", linewidth=1.0, label="min weighted")
        add_annotation_box(ax, weighted_residual_annotation, loc="upper right")
        ax.set_xlabel("time / ns", fontsize=12)
        ax.set_ylabel("weighted residual", fontsize=12)
        ax.set_title("Reconvolution weighted residuals", fontsize=14)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(output_directory / "reconvolution_residuals_weighted.png")
        fig.savefig(output_directory / "reconvolution_residuals_weighted_with_shifted_irf.png")
        plt.close(fig)

        if np.max(shifted_irf) > 0 and np.max(sample_counts) > 0:
            scaled_shifted_irf = shifted_irf / np.max(shifted_irf) * np.max(sample_counts)
        else:
            scaled_shifted_irf = shifted_irf

        raw_irf_visual = irf_on_sample_axis.copy()
        shifted_irf_visual = shifted_irf.copy()
        if np.max(raw_irf_visual) > 0:
            raw_irf_visual = raw_irf_visual / np.max(raw_irf_visual)
        if np.max(shifted_irf_visual) > 0:
            shifted_irf_visual = shifted_irf_visual / np.max(shifted_irf_visual)

        irf_shift_annotation = (
            f"Raw IRF peak = {raw_irf_peak_time:.3f} ns\n"
            f"Raw IRF peak on sample axis = {raw_irf_on_sample_peak_time:.3f} ns\n"
            f"Shifted IRF peak = {shifted_irf_peak_time:.3f} ns\n"
            f"Fitted t_shift = {fit.t_shift_ns:.3f} ns\n"
            f"Shift convention: IRF(t - t_shift)"
        )
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        ax.plot(sample_time_ns, raw_irf_visual, linewidth=1.3, label="Raw IRF")
        ax.plot(sample_time_ns, shifted_irf_visual, "--", linewidth=1.3, label="Shifted IRF")
        ax.axvline(raw_irf_peak_time, color="tab:red", linestyle=":", linewidth=1.2, label="raw IRF peak")
        ax.axvline(shifted_irf_peak_time, color="tab:brown", linestyle="-.", linewidth=1.2, label="shifted IRF peak")
        add_annotation_box(ax, irf_shift_annotation, loc="upper right")
        ax.set_xlabel("time / ns", fontsize=12)
        ax.set_ylabel("normalized intensity", fontsize=12)
        ax.set_title(f"Raw vs shifted IRF, t_shift = {fit.t_shift_ns:.3f} ns", fontsize=14)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(output_directory / "irf_raw_vs_shifted.png")
        plt.close(fig)

        comparison_annotation = (
            f"Lifetime \u03c4 = {fit.tau_ns:.3f} ns\n"
            f"Amplitude A = {fit.amplitude:.3g}\n"
            f"Background B = {fit.background:.3g}\n"
            f"t_shift = {fit.t_shift_ns:.3f} ns\n"
            f"Reduced chi-square = {fit.reduced_chi_square:.3g}\n"
            f"IRF FWHM = {irf_fwhm.fwhm_ns:.3f} ns\n"
            f"Sample peak time = {sample_peak_time:.3f} ns\n"
            f"Shifted IRF peak = {shifted_irf_peak_time:.3f} ns\n"
            f"IRF norm = area"
        )
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        ax.plot(sample_time_plot, sample_counts_plot, ".", markersize=2.8, alpha=0.75, label="Original sample decay")
        ax.plot(sample_time_plot, model_plot, color="tab:red", linewidth=2.0, label="Reconvolution fit")
        ax.plot(
            sample_time_plot,
            scaled_shifted_irf[sample_ignore_bins:],
            "--",
            color="tab:green",
            linewidth=1.2,
            label="Scaled shifted IRF",
        )
        add_annotation_box(ax, comparison_annotation, loc="upper right")
        ax.set_xlabel("time / ns", fontsize=12)
        ax.set_ylabel("counts", fontsize=12)
        ax.set_title("Sample decay vs reconvolution fit", fontsize=14)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(output_directory / "sample_linear_vs_reconvolution_fit.png")
        plt.close(fig)

        peak_window_start = sample_peak_time - 1.0
        peak_window_end = sample_peak_time + 1.5
        zoom_mask = (sample_time_ns >= peak_window_start) & (sample_time_ns <= peak_window_end)
        if not np.any(zoom_mask):
            raise ValueError("No sample data in automatic peak-region zoom window.")
        fit_peak_time = diagnostics["fit_peak_time"]
        zoom_annotation = (
            f"Sample peak = {sample_peak_time:.3f} ns\n"
            f"Fit peak = {fit_peak_time:.3f} ns\n"
            f"Raw IRF peak = {raw_irf_peak_time:.3f} ns\n"
            f"Shifted IRF peak = {shifted_irf_peak_time:.3f} ns\n"
            f"Fitted t_shift = {fit.t_shift_ns:.3f} ns\n"
            f"Sample - fit peak = {diagnostics['sample_fit_peak_shift']:.3f} ns\n"
            f"Sample - shifted IRF peak = {sample_peak_time - shifted_irf_peak_time:.3f} ns"
        )
        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        ax.plot(
            sample_time_ns[zoom_mask],
            sample_counts[zoom_mask],
            ".",
            markersize=3.2,
            alpha=0.75,
            label="Original sample decay",
        )
        ax.plot(
            sample_time_ns[zoom_mask],
            fit.model_counts[zoom_mask],
            color="tab:red",
            linewidth=2.0,
            label="Reconvolution fit",
        )
        ax.axvline(sample_peak_time, color="tab:purple", linestyle=":", linewidth=1.2, label="sample peak")
        ax.axvline(fit_peak_time, color="tab:blue", linestyle=":", linewidth=1.2, label="fit peak")
        ax.axvline(raw_irf_peak_time, color="tab:red", linestyle=":", linewidth=1.2, label="raw IRF peak")
        ax.axvline(shifted_irf_peak_time, color="tab:brown", linestyle="-.", linewidth=1.2, label="shifted IRF peak")
        add_annotation_box(ax, zoom_annotation, loc="upper right")
        ax.set_xlim(peak_window_start, peak_window_end)
        ax.set_xlabel("time / ns", fontsize=12)
        ax.set_ylabel("counts", fontsize=12)
        ax.set_title("Reconvolution peak-region zoom", fontsize=14)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(output_directory / "reconvolution_peak_region_zoom.png")
        fig.savefig(output_directory / "reconvolution_peak_region_zoom_with_raw_and_shifted_irf.png")
        fig.savefig(output_directory / "sample_vs_fit_peak_diagnostic.png")
        plt.close(fig)

        print("\nSaved annotated figures:")
        for name in (
            "sample_linear.png",
            "sample_log.png",
            "IRF_linear.png",
            "IRF_log.png",
            "reconvolution_fit_curve_only.png",
            "reconvolution_residuals_raw.png",
            "reconvolution_residuals_weighted.png",
            "reconvolution_residuals_weighted_with_shifted_irf.png",
            "reconvolution_peak_region_zoom.png",
            "reconvolution_peak_region_zoom_with_raw_and_shifted_irf.png",
            "irf_raw_vs_shifted.png",
            "sample_vs_fit_peak_diagnostic.png",
            "sample_linear_vs_reconvolution_fit.png",
        ):
            print(name)
    except Exception as exc:
        raise RuntimeError(f"Failed to save annotated output figures: {exc}") from exc


def check_time_alignment(
    irf_time_ns: np.ndarray,
    irf_counts_for_peak: np.ndarray,
    sample_time_ns: np.ndarray,
    sample_counts: np.ndarray,
    fit: FitResult,
    ignore_fraction_for_peak: Optional[float] = None,
) -> Dict[str, float]:
    """Print a diagnostic comparison of IRF peak, sample peak, and fitted t_shift.

    This diagnostic does not change the fitted result. peak_difference is a
    simple peak-based estimate, while fit.t_shift_ns is the least_squares
    optimized time shift from the reconvolution residual. They do not need to
    match exactly, but a large disagreement is a useful warning sign.
    """

    irf_time_ns, irf_counts_for_peak = _validate_decay_arrays(
        irf_time_ns,
        irf_counts_for_peak,
        "IRF time alignment check",
    )
    sample_time_ns, sample_counts = _validate_decay_arrays(
        sample_time_ns,
        sample_counts,
        "sample time alignment check",
    )
    if np.all(irf_counts_for_peak == 0):
        raise ValueError("IRF counts for peak check are all zero.")
    if np.all(sample_counts == 0):
        raise ValueError("Sample counts for peak check are all zero.")

    if ignore_fraction_for_peak is not None:
        irf_peak_time_axis, irf_peak_counts, irf_ignore_bins = get_analysis_region(
            irf_time_ns,
            irf_counts_for_peak,
            ignore_fraction_for_peak,
            label="IRF time alignment check",
        )
        sample_peak_time_axis, sample_peak_counts_axis, sample_ignore_bins = get_analysis_region(
            sample_time_ns,
            sample_counts,
            ignore_fraction_for_peak,
            label="sample time alignment check",
        )
    else:
        irf_peak_time_axis, irf_peak_counts, irf_ignore_bins = irf_time_ns, irf_counts_for_peak, 0
        sample_peak_time_axis, sample_peak_counts_axis, sample_ignore_bins = sample_time_ns, sample_counts, 0

    irf_peak_index_analysis = int(np.argmax(irf_peak_counts))
    sample_peak_index_analysis = int(np.argmax(sample_peak_counts_axis))
    irf_peak_index = irf_ignore_bins + irf_peak_index_analysis
    sample_peak_index = sample_ignore_bins + sample_peak_index_analysis

    irf_peak_time = float(irf_peak_time_axis[irf_peak_index_analysis])
    sample_peak_time = float(sample_peak_time_axis[sample_peak_index_analysis])

    peak_difference = sample_peak_time - irf_peak_time
    t_shift = float(fit.t_shift_ns)
    difference = peak_difference - t_shift

    print("\nTime alignment check")
    if ignore_fraction_for_peak is not None:
        print(f"Peak search ignores first {ignore_fraction_for_peak * 100.0:.1f}% of bins.")
    print(f"IRF peak index: {irf_peak_index}")
    print(f"IRF peak time: {irf_peak_time:.6f} ns")
    print(f"Sample peak index: {sample_peak_index}")
    print(f"Sample peak time: {sample_peak_time:.6f} ns")
    print(f"Sample - IRF peak difference: {peak_difference:.6f} ns")
    print(f"Fitted t_shift: {t_shift:.6f} ns")
    print(f"Difference between peak_difference and t_shift: {difference:.6f} ns")

    # The shift convention in this script is shifted_irf(t) = irf(t - t_shift).
    if t_shift > 0:
        print("Interpretation: positive t_shift shifts IRF to later time / right side.")
    elif t_shift < 0:
        print("Interpretation: negative t_shift shifts IRF to earlier time / left side.")
    else:
        print("Interpretation: t_shift is zero; no IRF shift.")

    if abs(difference) > 0.5:
        print(
            "WARNING: fitted t_shift differs strongly from the simple peak-time difference.\n"
            "This may indicate time-axis mismatch, wrong IRF/sample channel, excessive "
            "ignored region, or model mismatch."
        )

    lower, upper = t_shift_bounds_ns
    if np.isfinite(lower) and np.isfinite(upper):
        boundary_margin = max(0.05, 0.05 * (upper - lower))
        near_boundary = abs(t_shift - lower) <= boundary_margin or abs(t_shift - upper) <= boundary_margin
    else:
        near_boundary = False
    if near_boundary:
        print(
            "WARNING: t_shift is close to fitting boundary. Consider widening bounds "
            "or checking time alignment."
        )

    return {
        "irf_peak_index": float(irf_peak_index),
        "sample_peak_index": float(sample_peak_index),
        "irf_peak_time": irf_peak_time,
        "sample_peak_time": sample_peak_time,
        "peak_difference": peak_difference,
        "t_shift": t_shift,
        "difference": difference,
    }


def plot_time_alignment_check(
    irf_time_ns: np.ndarray,
    irf_counts_for_peak: np.ndarray,
    sample_time_ns: np.ndarray,
    sample_counts: np.ndarray,
    fit: FitResult,
    output_directory: str | os.PathLike[str],
    ignore_fraction: float = 0.1,
    plot_only_analysis_region: bool = False,
) -> Path:
    """Plot normalized IRF, sample decay, and shifted IRF for alignment review.

    This plot is only a time-alignment diagnostic and does not perform a new
    fit. The shifted IRF is generated from the already-fitted t_shift. When the
    plot hides the first 10%, the time axis is still not reset.
    """

    try:
        import matplotlib.pyplot as plt

        irf_time_ns, irf_counts_for_peak = _validate_decay_arrays(
            irf_time_ns,
            irf_counts_for_peak,
            "IRF alignment plot",
        )
        sample_time_ns, sample_counts = _validate_decay_arrays(
            sample_time_ns,
            sample_counts,
            "sample alignment plot",
        )
        if np.max(irf_counts_for_peak) <= 0:
            raise ValueError("IRF counts for alignment plot are all zero.")
        if np.max(sample_counts) <= 0:
            raise ValueError("Sample counts for alignment plot are all zero.")
        if not (0.0 <= ignore_fraction < 1.0):
            raise ValueError("ignore_fraction must be >= 0 and < 1.")

        irf_peak_index = int(np.argmax(irf_counts_for_peak))
        sample_peak_index = int(np.argmax(sample_counts))
        irf_peak_time = float(irf_time_ns[irf_peak_index])
        sample_peak_time = float(sample_time_ns[sample_peak_index])
        peak_difference = sample_peak_time - irf_peak_time

        irf_norm_plot = irf_counts_for_peak / np.max(irf_counts_for_peak)
        sample_norm_plot = sample_counts / np.max(sample_counts)

        irf_on_sample_axis = np.interp(
            sample_time_ns,
            irf_time_ns,
            irf_norm_plot,
            left=0.0,
            right=0.0,
        )
        irf_shifted_plot = shift_irf(sample_time_ns, irf_on_sample_axis, fit.t_shift_ns)
        if np.max(irf_shifted_plot) > 0:
            irf_shifted_plot = irf_shifted_plot / np.max(irf_shifted_plot)

        if plot_only_analysis_region:
            sample_time_plot, sample_plot, sample_ignore_bins = get_analysis_region(
                sample_time_ns,
                sample_norm_plot,
                ignore_fraction,
                label="sample alignment plot",
            )
            shifted_plot = irf_shifted_plot[sample_ignore_bins:]
            irf_time_plot, irf_plot, _ = get_analysis_region(
                irf_time_ns,
                irf_norm_plot,
                ignore_fraction,
                label="IRF alignment plot",
            )
        else:
            sample_time_plot = sample_time_ns
            sample_plot = sample_norm_plot
            shifted_plot = irf_shifted_plot
            irf_time_plot = irf_time_ns
            irf_plot = irf_norm_plot

        annotation = (
            f"IRF peak = {irf_peak_time:.3f} ns\n"
            f"Sample peak = {sample_peak_time:.3f} ns\n"
            f"Sample - IRF = {peak_difference:.3f} ns\n"
            f"Fitted t_shift = {fit.t_shift_ns:.3f} ns\n"
            f"tau = {fit.tau_ns:.3f} ns"
        )

        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        output_path = output_directory / "time_alignment_check.png"

        fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
        ax.plot(irf_time_plot, irf_plot, linewidth=1.2, label="IRF")
        ax.plot(sample_time_plot, sample_plot, linewidth=1.2, label="Sample decay")
        ax.plot(sample_time_plot, shifted_plot, "--", linewidth=1.2, label="Shifted IRF")
        ax.axvline(irf_peak_time, color="tab:red", linestyle=":", linewidth=1.2, label="IRF peak")
        ax.axvline(sample_peak_time, color="tab:purple", linestyle=":", linewidth=1.2, label="Sample peak")
        add_annotation_box(ax, annotation, loc="upper right")
        ax.set_xlabel("time / ns", fontsize=12)
        ax.set_ylabel("normalized counts", fontsize=12)
        ax.set_title("Time alignment check: IRF vs sample", fontsize=14)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)

        print(f"Saved time alignment check plot: {output_path}")
        return output_path
    except Exception as exc:
        raise RuntimeError(f"Failed to save time alignment check plot: {exc}") from exc


# =========================
# Main pipeline
# =========================


def _process_pt3_to_decay(
    label: str,
    file_path: str,
    selected_channel: Optional[int],
    manual_resolution_ns: Optional[float],
) -> DecayCurve:
    print(f"\nLoading {label}: {file_path}")
    raw = load_pt3_file(file_path)
    print(f"{label} reader backend: {raw.backend}")

    events = extract_photon_events(raw)
    if len(events.microtime) == 0:
        raise RuntimeError(f"{label} photon events are empty.")

    print(f"{label} total photon events: {len(events.microtime)}")
    _print_channel_counts(label, events)

    summary = _metadata_summary(events.metadata)
    resolution_ns = _microtime_resolution_ns(events.metadata, manual_resolution_ns)
    print(f"{label} microtime resolution: {resolution_ns:.12g} ns")
    print(f"{label} sync rate: {summary['sync_rate']}")
    print(f"{label} measurement duration: {summary['measurement_duration']}")

    filtered = filter_by_channel(events, selected_channel)
    if selected_channel is None:
        print(f"{label} selected detector channel: all")
    else:
        print(f"{label} selected detector channel: {selected_channel}")
        print(f"{label} selected-channel photon events: {len(filtered.microtime)}")

    decay = build_microtime_histogram(filtered, resolution_ns)
    print(f"{label} histogram bins: {len(decay.counts)}")
    return decay


def find_sample_pt3_files(batch_directory: str | os.PathLike[str]) -> list[Path]:
    """Find sample .pt3 files for batch processing."""

    directory = Path(batch_directory)
    if not directory.exists():
        raise FileNotFoundError(f"Sample batch directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Sample batch path is not a directory: {directory}")

    sample_files = sorted(directory.glob("*.pt3"))
    if exclude_irf_file_from_batch_samples:
        irf_path = Path(irf_pt3_file).resolve()
        sample_files = [path for path in sample_files if path.resolve() != irf_path]
    return sample_files


def prepare_fresh_results_folder(
    batch_directory: str | os.PathLike[str],
    results_folder_name: str,
) -> Path:
    """Create a fresh batch results folder, replacing only that child folder."""

    batch_dir = Path(batch_directory).resolve()
    folder_name = Path(results_folder_name)
    if folder_name.is_absolute() or len(folder_name.parts) != 1:
        raise ValueError(
            "batch_results_folder_name must be a single folder name, not a path."
        )

    results_dir = batch_dir / results_folder_name
    if results_dir.parent.resolve() != batch_dir:
        raise RuntimeError(f"Unsafe results folder path: {results_dir}")
    if results_dir.resolve(strict=False) == batch_dir:
        raise RuntimeError(f"Refusing to remove batch data directory: {batch_dir}")

    if results_dir.exists():
        if not results_dir.is_dir():
            raise NotADirectoryError(
                f"Results path exists but is not a folder: {results_dir}"
            )
        print("Existing results folder found. Removing old results...")
        try:
            shutil.rmtree(results_dir)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to remove old results folder: {results_dir}. "
                "Stop to avoid mixing old and new results."
            ) from exc

    try:
        results_dir.mkdir(parents=True, exist_ok=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to create fresh results folder: {results_dir}") from exc

    print(f"Created fresh results folder: {results_dir}")
    return results_dir


def run_pipeline_for_sample(
    sample_file: str | os.PathLike[str],
    output_directory: str | os.PathLike[str],
    irf_decay: DecayCurve,
    irf_norm: np.ndarray,
    irf_corrected: np.ndarray,
    irf_fwhm: FWHMResult,
    irf_baseline: float,
) -> FitResult:
    """Run the existing analysis pipeline for one sample file."""

    out_dir = Path(output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_decay = _process_pt3_to_decay(
        "sample",
        str(sample_file),
        sample_selected_channel,
        sample_microtime_resolution_ns,
    )

    if np.all(sample_decay.counts == 0):
        raise ValueError("Sample decay counts are all zero.")

    save_decay_csv(irf_decay.time_ns, irf_decay.counts, out_dir / "IRF_decay_curve.csv")
    save_decay_csv(sample_decay.time_ns, sample_decay.counts, out_dir / "sample_decay_curve.csv")

    sample_ignore_bins = int(len(sample_decay.counts) * ignore_fraction)
    if sample_ignore_bins >= len(sample_decay.counts):
        raise ValueError("Ignoring the initial region leaves no sample fitting data.")

    sample_analysis_counts = sample_decay.counts[sample_ignore_bins:]
    sample_peak_analysis_index = int(np.argmax(sample_analysis_counts))
    sample_peak_index = sample_ignore_bins + sample_peak_analysis_index
    sample_peak_time_ns = float(sample_decay.time_ns[sample_peak_index])

    irf_on_sample_axis = resample_irf_to_sample_time(
        irf_decay.time_ns,
        irf_norm,
        sample_decay.time_ns,
    )

    fit = fit_reconvolution(
        sample_decay.time_ns,
        sample_decay.counts,
        irf_on_sample_axis,
        sample_ignore_bins,
        t_shift_bounds=t_shift_bounds_ns,
        fit_label="final original shift",
    )

    print("\nTime-shift fit")
    print(
        "final fit: "
        f"tau = {fit.tau_ns:.6f} ns, "
        f"t_shift = {fit.t_shift_ns:.6f} ns, "
        f"reduced chi-square = {fit.reduced_chi_square:.6f}"
    )
    check_time_alignment(
        irf_time_ns=irf_decay.time_ns,
        irf_counts_for_peak=irf_corrected,
        sample_time_ns=sample_decay.time_ns,
        sample_counts=sample_decay.counts,
        fit=fit,
        ignore_fraction_for_peak=ignore_fraction,
    )

    ignored_start = float(sample_decay.time_ns[0])
    ignored_end = (
        float(sample_decay.time_ns[sample_ignore_bins - 1])
        if sample_ignore_bins > 0
        else float(sample_decay.time_ns[0])
    )
    fitting_start = float(sample_decay.time_ns[sample_ignore_bins])
    fitting_end = float(sample_decay.time_ns[-1])

    print("\nReconvolution fit results")
    print(f"fitted amplitude A: {fit.amplitude:.12g}")
    print(f"fitted lifetime tau: {fit.tau_ns:.12g} ns")
    print(f"fitted background B: {fit.background:.12g}")
    print(f"fitted t_shift: {fit.t_shift_ns:.12g} ns")
    print(f"reduced chi-square: {fit.reduced_chi_square:.12g}")
    print(f"IRF baseline: {irf_baseline:.12g}")
    print(f"IRF peak index: {irf_fwhm.peak_index}")
    print(f"IRF peak time: {irf_fwhm.peak_time_ns:.12g} ns")
    print(f"IRF FWHM: {irf_fwhm.fwhm_ns:.12g} ns")
    print(f"IRF HW: {irf_fwhm.hw_ns:.12g} ns")
    print(f"sample peak time: {sample_peak_time_ns:.12g} ns")
    if sample_ignore_bins > 0:
        print(f"ignored time range: {ignored_start:.12g} to {ignored_end:.12g} ns")
    else:
        print("ignored time range: none")
    print(f"fitting time range: {fitting_start:.12g} to {fitting_end:.12g} ns")
    print(f"ignored bins: {sample_ignore_bins}")
    print(f"fit status: {fit.message}")

    plot_all_annotated_outputs(
        sample_time_ns=sample_decay.time_ns,
        sample_counts=sample_decay.counts,
        irf_time_ns=irf_decay.time_ns,
        irf_counts=irf_decay.counts,
        irf_corrected=irf_corrected,
        irf_fwhm=irf_fwhm,
        irf_on_sample_axis=irf_on_sample_axis,
        fit=fit,
        ignore_fraction=ignore_fraction,
        output_directory=out_dir,
    )

    return fit


def main() -> None:
    batch_dir = Path(sample_batch_directory)
    results_root = prepare_fresh_results_folder(batch_dir, batch_results_folder_name)

    irf_decay = _process_pt3_to_decay(
        "IRF",
        irf_pt3_file,
        irf_selected_channel,
        irf_microtime_resolution_ns,
    )
    if np.all(irf_decay.counts == 0):
        raise ValueError("IRF decay counts are all zero.")

    irf_norm, irf_baseline, irf_corrected = normalize_irf(irf_decay.counts)
    print("IRF normalization used for fitting: area normalization")
    irf_fwhm = find_peak_and_fwhm(
        irf_decay.time_ns,
        irf_corrected,
        ignore_initial=ignore_initial_for_irf_fwhm,
        ignore_fraction_for_fwhm=ignore_fraction,
    )

    sample_files = find_sample_pt3_files(batch_dir)
    print(f"\nFound {len(sample_files)} sample .pt3 files.")
    if not sample_files:
        raise RuntimeError(f"No .pt3 files found in sample batch directory: {batch_dir}")

    summary_rows = []
    for index, sample_file in enumerate(sample_files, start=1):
        sample_output_dir = results_root / sample_file.stem
        print(f"\nProcessing sample {index}/{len(sample_files)}: {sample_file.name}")
        print(f"Saving results to: {sample_output_dir}")

        row = {
            "sample_file": str(sample_file),
            "output_folder": str(sample_output_dir),
            "tau_ns": np.nan,
            "background": np.nan,
            "amplitude": np.nan,
            "t_shift_ns": np.nan,
            "reduced_chi_square": np.nan,
            "fit_success": False,
            "error_message": "",
        }

        try:
            fit = run_pipeline_for_sample(
                sample_file=sample_file,
                output_directory=sample_output_dir,
                irf_decay=irf_decay,
                irf_norm=irf_norm,
                irf_corrected=irf_corrected,
                irf_fwhm=irf_fwhm,
                irf_baseline=irf_baseline,
            )
            row.update(
                {
                    "tau_ns": fit.tau_ns,
                    "background": fit.background,
                    "amplitude": fit.amplitude,
                    "t_shift_ns": fit.t_shift_ns,
                    "reduced_chi_square": fit.reduced_chi_square,
                    "fit_success": True,
                }
            )
            print(f"Finished sample {index}/{len(sample_files)}")
        except Exception as exc:
            row["error_message"] = str(exc)
            print(f"ERROR processing sample {index}/{len(sample_files)}: {sample_file.name}")
            print(exc)
            print("Continuing with next sample.")

        summary_rows.append(row)

    summary_path = results_root / "batch_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"\nSaved batch summary CSV: {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nERROR:")
        print(exc)
        raise
