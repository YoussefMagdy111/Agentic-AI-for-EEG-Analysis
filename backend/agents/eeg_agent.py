import mne
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import io
import warnings
warnings.filterwarnings("ignore")


BANDS = {
    "Delta": (0.5,  4.0),
    "Theta": (4.0,  8.0),
    "Alpha": (8.0,  13.0),
    "Beta":  (13.0, 30.0),
    "Gamma": (30.0, 100.0),
}

# ══════════════════════════════════════════════════════════════════════════════
#  SEIZURE / EPILEPTIFORM DETECTION THRESHOLDS
# ══════════════════════════════════════════════════════════════════════════════
SEIZURE_AMPLITUDE_MULTIPLIER = 4.0   # spike must exceed mean + N*std
SPIKE_MIN_DURATION_MS        = 20    # shortest valid spike (ms)
SPIKE_MAX_DURATION_MS        = 200   # longest valid spike (ms)
SHARP_WAVE_MAX_DURATION_MS   = 350   # sharp waves up to 350 ms
RHYTHMIC_WINDOW_SEC          = 5.0   # window size for rhythmic activity check
RHYTHMIC_FREQ_RANGE          = (2.0, 30.0)  # Hz — ictal rhythmic range
RHYTHMIC_POWER_RATIO         = 6.0   # fold-increase to flag rhythmic burst


# ══════════════════════════════════════════════════════════════════════════════
#  ENHANCED EEG AGENT
# ══════════════════════════════════════════════════════════════════════════════
class EEGAgent:
    """
    Enhanced EEG analysis agent with seizure/epileptiform detection.

    Capabilities:
      1. Frequency-band power (Delta / Theta / Alpha / Beta / Gamma) via FFT
      2. Artifact detection & removal (eye-blinks + muscle noise) via ICA
      3. Channel-wise peak analysis (per-channel, not global mean)
      4. PSD plots — returned as PNG bytes
      5. [NEW] Seizure & epileptiform discharge detection
      6. [NEW] Epoch-based temporal band power analysis
      7. [NEW] Alpha peak frequency (IAF) tracker
      8. [NEW] Channel quality / bad channel detection
    """

    def __init__(self, file_path: str):
        self.file_path  = file_path
        self.raw        = None
        self.raw_orig   = None
        self._psd_bytes: bytes | None = None

    # ──────────────────────────────────────────────────────────────────────────
    #  PUBLIC: main entry point
    # ──────────────────────────────────────────────────────────────────────────
    def analyze(self) -> dict:
        """
        Run the full pipeline and return a rich summary dict.

        Keys (original)
        ---------------
        channels, channel_names, duration_sec, sampling_rate, mean_activity,
        band_power, band_power_relative, channel_stats, peaks_detected,
        ica_excluded, artifacts_removed, psd_png

        Keys (new)
        ----------
        bad_channels         : list[str]   — flat / noisy / saturated channels
        epileptiform_events  : list[dict]  — detected spikes / sharp waves
        seizure_risk         : str         — "low" | "moderate" | "high"
        epoch_band_power     : list[dict]  — band power per 2-second epoch
        alpha_peak_freq      : float | None — individual alpha frequency (Hz)
        """
        self._load_and_preprocess()

        # --- NEW: bad channel detection (before ICA) ---
        bad_channels = self._detect_bad_channels()

        self._run_ica()

        data, times = self.raw[:, :]
        sfreq       = self.raw.info["sfreq"]

        # --- NEW: epileptiform detection ---
        epileptiform_events, seizure_risk = self._detect_epileptiform(data, sfreq)

        # --- NEW: epoch-based band power ---
        epoch_band_power = self._compute_epoch_band_power(data, sfreq)

        # --- NEW: alpha peak frequency ---
        alpha_peak_freq = self._compute_alpha_peak(data, sfreq)

        summary = {
            # ── Basic ──────────────────────────────────────────────
            "channels":      len(self.raw.ch_names),
            "channel_names": self.raw.ch_names,
            "duration_sec":  round(len(times) / sfreq, 2),
            "sampling_rate": sfreq,
            "mean_activity": float(np.mean(data)),

            # ── Frequency bands ────────────────────────────────────
            **self._compute_band_power(data, sfreq),

            # ── Channel-wise stats ─────────────────────────────────
            **self._channel_wise_analysis(data),

            # ── ICA info ───────────────────────────────────────────
            "ica_excluded":      getattr(self, "_ica_excluded", []),
            "artifacts_removed": len(getattr(self, "_ica_excluded", [])) > 0,

            # ── NEW: quality & pathology ───────────────────────────
            "bad_channels":       bad_channels,
            "epileptiform_events": epileptiform_events,
            "seizure_risk":        seizure_risk,
            "epoch_band_power":    epoch_band_power,
            "alpha_peak_freq":     alpha_peak_freq,
        }

        summary["psd_png"] = self._generate_psd_plots(data, sfreq, summary)
        return summary

    # ──────────────────────────────────────────────────────────────────────────
    #  1. LOAD & PREPROCESS
    # ──────────────────────────────────────────────────────────────────────────
    def _load_and_preprocess(self):
        raw = mne.io.read_raw_edf(self.file_path, preload=True, verbose=False)
        if any(ch == "eeg" for ch in raw.get_channel_types()):
            raw.pick_types(eeg=True, verbose=False)
        nyquist = raw.info["sfreq"] / 2.0
        h_freq  = min(100.0, nyquist - 1.0)
        raw.filter(l_freq=0.5, h_freq=h_freq, verbose=False)
        try:
            notch_freqs = [f for f in [50.0, 60.0] if f < nyquist]
            if notch_freqs:
                raw.notch_filter(freqs=notch_freqs, verbose=False)
        except Exception:
            pass
        self.raw_orig = raw.copy()
        self.raw      = raw

    # ──────────────────────────────────────────────────────────────────────────
    #  2. ICA ARTIFACT DETECTION & REMOVAL
    # ──────────────────────────────────────────────────────────────────────────
    def _run_ica(self):
        n_channels   = len(self.raw.ch_names)
        n_components = min(20, n_channels - 1)
        if n_components < 2:
            self._ica_excluded = []
            return
        ica = mne.preprocessing.ICA(
            n_components=n_components, method="fastica",
            random_state=42, max_iter=400, verbose=False,
        )
        ica.fit(self.raw, verbose=False)
        excluded = []
        frontal_chs = [c for c in self.raw.ch_names
                       if any(c.upper().startswith(p)
                              for p in ["FP1", "FP2", "FPZ", "AF"])]
        if frontal_chs:
            try:
                eog_idx, _ = ica.find_bads_eog(
                    self.raw, ch_name=frontal_chs[:2], threshold=3.0, verbose=False)
                excluded += eog_idx
            except Exception:
                pass
        try:
            muscle_idx, _ = ica.find_bads_muscle(self.raw, verbose=False)
            excluded += muscle_idx
        except Exception:
            pass
        excluded    = list(set(excluded))
        ica.exclude = excluded
        ica.apply(self.raw, verbose=False)
        self._ica_excluded = excluded

    # ──────────────────────────────────────────────────────────────────────────
    #  3. FREQUENCY BAND POWER (FFT / Welch)
    # ──────────────────────────────────────────────────────────────────────────
    def _compute_band_power(self, data: np.ndarray, sfreq: float) -> dict:
        from scipy.signal import welch
        n_per_seg  = min(int(sfreq * 4), data.shape[1])
        band_power = {}
        nyquist    = sfreq / 2.0
        for band, (flo, fhi) in BANDS.items():
            fhi = min(fhi, nyquist - 0.5)
            if flo >= fhi:
                band_power[band] = 0.0
                continue
            powers = []
            for ch_data in data:
                freqs, psd = welch(ch_data, fs=sfreq, nperseg=n_per_seg)
                mask = (freqs >= flo) & (freqs <= fhi)
                powers.append(np.trapz(psd[mask], freqs[mask]))
            band_power[band] = float(np.mean(powers))
        total = sum(band_power.values()) or 1.0
        band_power_relative = {b: round(v / total, 4)
                                for b, v in band_power.items()}
        return {"band_power": band_power, "band_power_relative": band_power_relative}

    # ──────────────────────────────────────────────────────────────────────────
    #  4. CHANNEL-WISE ANALYSIS
    # ──────────────────────────────────────────────────────────────────────────
    def _channel_wise_analysis(self, data: np.ndarray) -> dict:
        global_mean = np.mean(data)
        global_std  = np.std(data)
        threshold   = global_mean + 2 * global_std
        channel_stats = []
        total_peaks   = 0
        for i, ch_name in enumerate(self.raw.ch_names):
            ch_data = data[i]
            ch_mean = float(np.mean(ch_data))
            ch_std  = float(np.std(ch_data))
            peaks   = int(np.sum(ch_data > threshold))
            total_peaks += peaks
            channel_stats.append({
                "channel": ch_name,
                "mean":    round(ch_mean, 8),
                "std":     round(ch_std,  8),
                "peaks":   peaks,
            })
        channel_stats.sort(key=lambda x: x["peaks"], reverse=True)
        return {"channel_stats": channel_stats, "peaks_detected": total_peaks}

    # ══════════════════════════════════════════════════════════════════════════
    #  NEW FEATURE 1 — SEIZURE / EPILEPTIFORM DISCHARGE DETECTION
    # ══════════════════════════════════════════════════════════════════════════
    def _detect_epileptiform(
        self, data: np.ndarray, sfreq: float
    ) -> tuple[list[dict], str]:
        """
        Detect epileptiform activity using three complementary strategies:

        Strategy A — Amplitude spike detection
            Any sample exceeding mean + 4σ (global) whose surrounding half-width
            falls within the spike (20–200 ms) or sharp-wave (200–350 ms) range.

        Strategy B — Rhythmic ictal activity
            Sliding 5-second windows: if band power in 2–30 Hz rises > 6× the
            baseline in ≥2 channels simultaneously, flag as possible ictal burst.

        Strategy C — Inter-hemispheric asymmetry (focal onset indicator)
            Compare left vs right homologous pairs; sustained >3× amplitude
            asymmetry for >1 s may indicate focal pathology.

        Returns
        -------
        events     : list of dicts with keys: type, channel, time_sec, amplitude
        risk_level : "low" | "moderate" | "high"
        """
        from scipy.signal import find_peaks, welch

        events  = []
        n_samp  = data.shape[1]

        global_mean = np.mean(data)
        global_std  = np.std(data)
        threshold   = global_mean + SEIZURE_AMPLITUDE_MULTIPLIER * global_std

        spike_min   = int(SPIKE_MIN_DURATION_MS   / 1000 * sfreq)
        spike_max   = int(SPIKE_MAX_DURATION_MS   / 1000 * sfreq)
        sharp_max   = int(SHARP_WAVE_MAX_DURATION_MS / 1000 * sfreq)

        # ── Strategy A: amplitude spikes per channel ──────────────────────────
        for ch_idx, ch_name in enumerate(self.raw.ch_names):
            ch_data  = data[ch_idx]
            abs_data = np.abs(ch_data)

            # find_peaks: minimum prominence = 3*std so noise peaks are ignored
            peaks, props = find_peaks(
                abs_data,
                height=abs(threshold),
                prominence=3 * global_std,
                width=(spike_min, sharp_max),   # full width at half-max in samples
            )

            for pk, width in zip(peaks, props.get("widths", [])):
                time_sec  = float(pk) / sfreq
                amplitude = float(abs_data[pk])
                if width <= spike_max:
                    etype = "spike"
                elif width <= sharp_max:
                    etype = "sharp_wave"
                else:
                    continue   # too wide to be epileptiform

                events.append({
                    "type":      etype,
                    "channel":   ch_name,
                    "time_sec":  round(time_sec, 3),
                    "amplitude": round(amplitude, 6),
                    "width_ms":  round(width / sfreq * 1000, 1),
                })

        # ── Strategy B: rhythmic ictal activity (sliding window) ─────────────
        window_samp = int(RHYTHMIC_WINDOW_SEC * sfreq)
        step_samp   = window_samp // 2   # 50 % overlap
        n_per_seg   = min(int(sfreq * 2), window_samp)

        # compute baseline power in rhythmic band from first 10 s (or full file)
        baseline_len = min(int(10 * sfreq), n_samp)
        baseline_powers = []
        for ch_data in data:
            f, p = welch(ch_data[:baseline_len], fs=sfreq, nperseg=n_per_seg)
            mask = (f >= RHYTHMIC_FREQ_RANGE[0]) & (f <= RHYTHMIC_FREQ_RANGE[1])
            baseline_powers.append(np.trapz(p[mask], f[mask]))
        baseline_mean = float(np.mean(baseline_powers)) or 1e-12

        for start in range(0, n_samp - window_samp, step_samp):
            end      = start + window_samp
            segment  = data[:, start:end]
            ch_flags = 0
            for ch_data in segment:
                f, p = welch(ch_data, fs=sfreq, nperseg=n_per_seg)
                mask = (f >= RHYTHMIC_FREQ_RANGE[0]) & (f <= RHYTHMIC_FREQ_RANGE[1])
                seg_power = np.trapz(p[mask], f[mask])
                if seg_power > RHYTHMIC_POWER_RATIO * baseline_mean:
                    ch_flags += 1
            if ch_flags >= 2:   # ≥2 channels → generalised pattern
                events.append({
                    "type":      "rhythmic_ictal_burst",
                    "channel":   "generalised",
                    "time_sec":  round(start / sfreq, 3),
                    "amplitude": None,
                    "width_ms":  round(RHYTHMIC_WINDOW_SEC * 1000, 0),
                })

        # ── Strategy C: inter-hemispheric asymmetry ───────────────────────────
        ch_names_upper = [c.upper() for c in self.raw.ch_names]
        pairs = [("FP1","FP2"),("F3","F4"),("C3","C4"),("P3","P4"),("O1","O2")]
        for left_label, right_label in pairs:
            try:
                li = ch_names_upper.index(left_label)
                ri = ch_names_upper.index(right_label)
            except ValueError:
                continue
            ratio = np.abs(data[li]) / (np.abs(data[ri]) + 1e-12)
            asymmetric_samples = np.sum(ratio > 3.0)
            if asymmetric_samples > sfreq:   # sustained > 1 second
                events.append({
                    "type":      "focal_asymmetry",
                    "channel":   f"{self.raw.ch_names[li]}-{self.raw.ch_names[ri]}",
                    "time_sec":  None,
                    "amplitude": round(float(np.median(ratio[ratio > 3.0])), 2),
                    "width_ms":  None,
                })

        # ── Risk stratification ───────────────────────────────────────────────
        spike_count   = sum(1 for e in events if e["type"] in ("spike", "sharp_wave"))
        rhythmic_count = sum(1 for e in events if e["type"] == "rhythmic_ictal_burst")
        asymmetry_count = sum(1 for e in events if e["type"] == "focal_asymmetry")

        if rhythmic_count >= 2 or spike_count >= 10:
            risk = "high"
        elif rhythmic_count == 1 or spike_count >= 3 or asymmetry_count >= 2:
            risk = "moderate"
        else:
            risk = "low"

        return events, risk

    # ══════════════════════════════════════════════════════════════════════════
    #  NEW FEATURE 2 — EPOCH-BASED TEMPORAL BAND POWER
    # ══════════════════════════════════════════════════════════════════════════
    def _compute_epoch_band_power(
        self, data: np.ndarray, sfreq: float, epoch_sec: float = 2.0
    ) -> list[dict]:
        """
        Slice the signal into fixed-length non-overlapping epochs and compute
        band power per epoch. Returns a list of dicts suitable for time-series
        plotting:

            [{"time_sec": 0.0, "Delta": 12.3, "Theta": 4.1, ...}, ...]

        This enables visualising how brain state evolves over the recording.
        """
        from scipy.signal import welch

        epoch_samp = int(epoch_sec * sfreq)
        n_samp     = data.shape[1]
        n_per_seg  = min(int(sfreq * 2), epoch_samp)
        nyquist    = sfreq / 2.0
        results    = []

        for start in range(0, n_samp - epoch_samp + 1, epoch_samp):
            end     = start + epoch_samp
            segment = data[:, start:end]
            epoch_dict = {"time_sec": round(start / sfreq, 2)}

            for band, (flo, fhi) in BANDS.items():
                fhi = min(fhi, nyquist - 0.5)
                if flo >= fhi:
                    epoch_dict[band] = 0.0
                    continue
                powers = []
                for ch_data in segment:
                    f, p = welch(ch_data, fs=sfreq, nperseg=n_per_seg)
                    mask = (f >= flo) & (f <= fhi)
                    if mask.any():
                        powers.append(float(np.trapz(p[mask], f[mask])))
                epoch_dict[band] = round(float(np.mean(powers)), 6) if powers else 0.0

            results.append(epoch_dict)

        return results

    # ══════════════════════════════════════════════════════════════════════════
    #  NEW FEATURE 3 — INDIVIDUAL ALPHA PEAK FREQUENCY (IAF)
    # ══════════════════════════════════════════════════════════════════════════
    def _compute_alpha_peak(
        self, data: np.ndarray, sfreq: float
    ) -> float | None:
        """
        Estimate the Individual Alpha Frequency (IAF) — the frequency of the
        dominant spectral peak within the 7–13 Hz alpha band.

        Preferentially uses posterior channels (O1, O2, Pz, P3, P4) where
        alpha is strongest. Falls back to all channels.

        Returns the IAF in Hz, or None if no clear peak is detected.
        """
        from scipy.signal import welch, find_peaks

        posterior_labels = ["O1", "O2", "OZ", "PZ", "P3", "P4", "P7", "P8"]
        ch_upper         = [c.upper() for c in self.raw.ch_names]
        posterior_idx    = [i for i, c in enumerate(ch_upper)
                            if c in posterior_labels]
        target_data      = (data[posterior_idx]
                            if posterior_idx else data)

        n_per_seg = min(int(sfreq * 8), data.shape[1])   # 8-sec windows for freq resolution
        alpha_lo, alpha_hi = 7.0, 13.0

        all_peaks = []
        for ch_data in target_data:
            freqs, psd = welch(ch_data, fs=sfreq, nperseg=n_per_seg)
            mask       = (freqs >= alpha_lo) & (freqs <= alpha_hi)
            if not mask.any():
                continue
            alpha_freqs = freqs[mask]
            alpha_psd   = psd[mask]
            peaks, props = find_peaks(alpha_psd, prominence=np.max(alpha_psd) * 0.1)
            if len(peaks) == 0:
                continue
            # pick the peak with highest prominence
            best = peaks[np.argmax(props["prominences"])]
            all_peaks.append(float(alpha_freqs[best]))

        if not all_peaks:
            return None
        return round(float(np.median(all_peaks)), 2)

    # ══════════════════════════════════════════════════════════════════════════
    #  NEW FEATURE 4 — BAD CHANNEL DETECTION
    # ══════════════════════════════════════════════════════════════════════════
    def _detect_bad_channels(self) -> list[str]:
        """
        Flag channels that are:
          - Flat      : std < 0.1 µV (dead electrode)
          - Noisy     : std > 5× global median std (excessive noise)
          - Saturated : >5 % of samples at min or max amplitude

        Returns a list of bad channel names.
        """
        data, _ = self.raw_orig[:, :]
        stds     = np.std(data, axis=1)
        med_std  = np.median(stds) or 1e-12
        bad      = []

        for i, ch_name in enumerate(self.raw_orig.ch_names):
            ch_data = data[i]
            ch_std  = stds[i]

            if ch_std < 0.1e-6:                          # flat (dead)
                bad.append(ch_name)
                continue
            if ch_std > 5.0 * med_std:                   # excessively noisy
                bad.append(ch_name)
                continue
            ch_min, ch_max = ch_data.min(), ch_data.max()
            sat_lo = np.sum(ch_data == ch_min) / len(ch_data)
            sat_hi = np.sum(ch_data == ch_max) / len(ch_data)
            if sat_lo > 0.05 or sat_hi > 0.05:           # saturated
                bad.append(ch_name)

        return bad

    # ──────────────────────────────────────────────────────────────────────────
    #  5. PSD PLOTS (original + seizure annotation overlay)
    # ──────────────────────────────────────────────────────────────────────────
    def _generate_psd_plots(
        self,
        data: np.ndarray,
        sfreq: float,
        summary: dict,
    ) -> bytes:
        from scipy.signal import welch

        NAVY  = "#0D1B2A"
        TEAL  = "#1B6CA8"
        LIGHT = "#E8F4FD"
        RED   = "#C0392B"
        BAND_COLORS = {
            "Delta": "#4A90D9", "Theta": "#5CB85C",
            "Alpha": "#F0AD4E", "Beta":  "#D9534F", "Gamma": "#9B59B6",
        }

        fig = plt.figure(figsize=(16, 12), facecolor=LIGHT)
        fig.suptitle("EEG Signal Analysis Report", fontsize=16,
                     fontweight="bold", color=NAVY, y=0.98)

        gs = gridspec.GridSpec(3, 2, figure=fig,
                               hspace=0.50, wspace=0.35,
                               left=0.07, right=0.97,
                               top=0.92, bottom=0.06)

        ax_psd   = fig.add_subplot(gs[0, 0])
        ax_bar   = fig.add_subplot(gs[0, 1])
        ax_heat  = fig.add_subplot(gs[1, 0])
        ax_pie   = fig.add_subplot(gs[1, 1])
        ax_epoch = fig.add_subplot(gs[2, 0])   # NEW: epoch timeline
        ax_iaf   = fig.add_subplot(gs[2, 1])   # NEW: alpha PSD with IAF marker

        n_per_seg = min(int(sfreq * 4), data.shape[1])

        # ── [0,0] Average PSD ────────────────────────────────────────────────
        all_psds = []
        for ch_data in data:
            freqs, psd = welch(ch_data, fs=sfreq, nperseg=n_per_seg)
            all_psds.append(psd)
        mean_psd = np.mean(all_psds, axis=0)
        std_psd  = np.std(all_psds,  axis=0)

        ax_psd.semilogy(freqs, mean_psd, color=TEAL, lw=1.8, label="Mean PSD")
        ax_psd.fill_between(freqs,
                             np.maximum(mean_psd - std_psd, 1e-20),
                             mean_psd + std_psd,
                             alpha=0.2, color=TEAL, label="±1 SD")
        for band, (flo, fhi) in BANDS.items():
            mask = (freqs >= flo) & (freqs <= fhi)
            if mask.any():
                ax_psd.fill_between(freqs[mask], 1e-20, mean_psd[mask],
                                    alpha=0.35, color=BAND_COLORS[band], label=band)
        nyquist = sfreq / 2.0
        ax_psd.set_xlim(0, min(nyquist - 1.0, 60))
        ax_psd.set_xlabel("Frequency (Hz)", color=NAVY, fontsize=9)
        ax_psd.set_ylabel("Power (µV²/Hz)",  color=NAVY, fontsize=9)
        ax_psd.set_title("Average Power Spectral Density", color=NAVY,
                         fontsize=10, fontweight="bold")
        ax_psd.legend(fontsize=7, ncol=2, loc="upper right")
        ax_psd.set_facecolor("white")
        ax_psd.tick_params(colors=NAVY, labelsize=8)

        # ── [0,1] Band power bar chart ───────────────────────────────────────
        band_names = list(summary["band_power"].keys())
        band_vals  = [summary["band_power"][b] for b in band_names]
        bar_colors = [BAND_COLORS[b] for b in band_names]
        bars = ax_bar.bar(band_names, band_vals, color=bar_colors,
                          edgecolor="white", linewidth=0.8, zorder=3)
        ax_bar.set_ylabel("Mean Power (µV²)", color=NAVY, fontsize=9)
        ax_bar.set_title("Band Power (absolute)", color=NAVY,
                         fontsize=10, fontweight="bold")
        ax_bar.set_facecolor("white")
        ax_bar.tick_params(colors=NAVY, labelsize=8)
        ax_bar.grid(axis="y", color="#BDD7EE", linewidth=0.6, zorder=0)
        for bar, val in zip(bars, band_vals):
            ax_bar.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() * 1.02,
                        f"{val:.2e}", ha="center", va="bottom",
                        fontsize=7, color=NAVY)

        # ── [1,0] Per-channel peak heatmap ───────────────────────────────────
        top_n     = min(20, len(summary["channel_stats"]))
        top_stats = summary["channel_stats"][:top_n]
        ch_labels = [s["channel"] for s in top_stats]
        ch_peaks  = np.array([[s["peaks"]] for s in top_stats])

        # Mark bad channels in red
        bad_set = set(summary.get("bad_channels", []))
        label_colors = [RED if l in bad_set else NAVY for l in ch_labels]

        im = ax_heat.imshow(ch_peaks, aspect="auto", cmap="YlOrRd",
                            interpolation="nearest")
        ax_heat.set_yticks(range(top_n))
        ax_heat.set_yticklabels(ch_labels, fontsize=7)
        for tick_label, color in zip(ax_heat.get_yticklabels(), label_colors):
            tick_label.set_color(color)
        ax_heat.set_xticks([])
        ax_heat.set_title(f"Per-Channel Peak Count (top {top_n})  [red=bad ch]",
                          color=NAVY, fontsize=10, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7, colors=NAVY)
        cbar.set_label("Peaks", fontsize=8, color=NAVY)

        # ── [1,1] Relative band power pie ────────────────────────────────────
        rel_vals = [summary["band_power_relative"][b] for b in band_names]
        wedges, texts, autotexts = ax_pie.pie(
            rel_vals, labels=band_names, colors=bar_colors,
            autopct="%1.1f%%", startangle=140,
            wedgeprops=dict(edgecolor="white", linewidth=1.2),
            textprops=dict(fontsize=8, color=NAVY),
        )
        for at in autotexts:
            at.set_fontsize(7)
        ax_pie.set_title("Relative Band Power (%)", color=NAVY,
                         fontsize=10, fontweight="bold")

        # ── [2,0] NEW: Epoch band power timeline ─────────────────────────────
        epoch_data = summary.get("epoch_band_power", [])
        if epoch_data:
            times_ep = [e["time_sec"] for e in epoch_data]
            for band in ["Delta", "Alpha", "Beta"]:
                vals = [e.get(band, 0) for e in epoch_data]
                ax_epoch.plot(times_ep, vals, label=band,
                              color=BAND_COLORS[band], lw=1.2, alpha=0.8)

            # Overlay seizure event markers
            for ev in summary.get("epileptiform_events", []):
                if ev.get("time_sec") is not None:
                    ev_color = RED if ev["type"] in ("spike", "sharp_wave") else "orange"
                    ax_epoch.axvline(ev["time_sec"], color=ev_color,
                                     alpha=0.6, linewidth=0.8, linestyle="--")

            ax_epoch.set_xlabel("Time (s)", color=NAVY, fontsize=9)
            ax_epoch.set_ylabel("Power (µV²)", color=NAVY, fontsize=9)
            ax_epoch.set_title("Band Power Over Time  [dashed=epileptiform events]",
                               color=NAVY, fontsize=10, fontweight="bold")
            ax_epoch.legend(fontsize=7)
            ax_epoch.set_facecolor("white")
            ax_epoch.tick_params(colors=NAVY, labelsize=8)

        # ── [2,1] NEW: Alpha band PSD with IAF marker ─────────────────────────
        n_per_seg_long = min(int(sfreq * 8), data.shape[1])
        alpha_psds = []
        for ch_data in data:
            f, p = welch(ch_data, fs=sfreq, nperseg=n_per_seg_long)
            alpha_psds.append(p)
        mean_alpha_psd = np.mean(alpha_psds, axis=0)
        alpha_mask = (f >= 6) & (f <= 15)
        ax_iaf.plot(f[alpha_mask], mean_alpha_psd[alpha_mask],
                    color=BAND_COLORS["Alpha"], lw=1.8)
        ax_iaf.fill_between(f[alpha_mask], 0, mean_alpha_psd[alpha_mask],
                            alpha=0.2, color=BAND_COLORS["Alpha"])

        iaf = summary.get("alpha_peak_freq")
        if iaf:
            ax_iaf.axvline(iaf, color=RED, linewidth=1.5, linestyle="--",
                           label=f"IAF = {iaf} Hz")
            ax_iaf.legend(fontsize=8)

        ax_iaf.set_xlabel("Frequency (Hz)", color=NAVY, fontsize=9)
        ax_iaf.set_ylabel("Power (µV²/Hz)",  color=NAVY, fontsize=9)
        ax_iaf.set_title("Alpha Band PSD + Individual Alpha Frequency",
                         color=NAVY, fontsize=10, fontweight="bold")
        ax_iaf.set_facecolor("white")
        ax_iaf.tick_params(colors=NAVY, labelsize=8)

        # ── Save ──────────────────────────────────────────────────────────────
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                    facecolor=LIGHT)
        plt.close(fig)
        buf.seek(0)
        return buf.read()


# ══════════════════════════════════════════════════════════════════════════════
#  QUICK SMOKE-TEST
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys, json

    if len(sys.argv) < 2:
        print("Usage: python eeg_agent.py <path_to.edf>")
        sys.exit(1)

    agent   = EEGAgent(sys.argv[1])
    summary = agent.analyze()

    printable = {k: v for k, v in summary.items() if k != "psd_png"}
    print(json.dumps(printable, indent=2, default=str))

    with open("eeg_psd_report.png", "wb") as f:
        f.write(summary["psd_png"])
    print("\n✅  PSD plot saved to eeg_psd_report.png")
