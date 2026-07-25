

from __future__ import annotations

import io
import warnings
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
warnings.filterwarnings("ignore")



STAGE_ORDER  = ["Wake", "REM", "N1", "N2", "N3"]
STAGE_Y      = {"Wake": 4, "REM": 3, "N1": 2, "N2": 1, "N3": 0}
STAGE_COLORS = {
    "Wake": "#E74C3C",   # red
    "REM":  "#9B59B6",   # purple
    "N1":   "#5DADE2",   # light blue
    "N2":   "#1B6CA8",   # mid blue
    "N3":   "#0D1B2A",   # dark navy
}

# Spectral thresholds for rule-based staging
#  — derived from AASM EEG criteria and Rechtschaffen & Kales
RULE_THRESHOLDS = {
    "wake_alpha_ratio"  : 0.25,   # alpha relative power > 25 % → likely wake
    "n3_delta_ratio"    : 0.20,   # delta relative power > 20 % → N3
    "n2_spindle_band"   : (11, 16),  # sleep spindle frequency range (Hz)
    "n2_spindle_thresh" : 0.12,   # sigma (spindle) relative power for N2
    "rem_theta_ratio"   : 0.18,   # theta relative power for REM characterisation
}


# ══════════════════════════════════════════════════════════════════════════════
#  SLEEP AGENT
# ══════════════════════════════════════════════════════════════════════════════
class SleepAgent:

    def __init__(self):
        self._yasa_available = self._check_yasa()

    # ──────────────────────────────────────────────────────────────────────────
    def classify(self, raw_mne, eeg_summary: Optional[dict] = None) -> dict:
        """
        Classify sleep stages from an MNE Raw object.

        Parameters
        ----------
        raw_mne     : mne.io.Raw (already loaded, filtered)
        eeg_summary : optional dict from EEGAgent.analyze() for extra context

        Returns
        -------
        dict — see module docstring
        """
        try:
            if self._yasa_available:
                return self._classify_yasa(raw_mne)
        except Exception as e:
            print(f"YASA staging failed ({e}), falling back to rule-based.")

        return self._classify_rule_based(raw_mne)

    # ══════════════════════════════════════════════════════════════════════════
    #  METHOD 1 — YASA (preferred)
    # ══════════════════════════════════════════════════════════════════════════
    def _classify_yasa(self, raw_mne) -> dict:
        import yasa

        # YASA needs a central channel (C3 or C4) for optimal accuracy.
        ch_upper = [c.upper() for c in raw_mne.ch_names]
        c_channels = [raw_mne.ch_names[i] for i, c in enumerate(ch_upper)
                      if c in ("C3", "C4", "CZ")]
        eeg_name = c_channels[0] if c_channels else raw_mne.ch_names[0]

        sfreq = raw_mne.info["sfreq"]
        data, _ = raw_mne[eeg_name, :]
        eeg_data = data.squeeze() * 1e6   # convert V → µV for YASA

        sls = yasa.SleepStaging(raw_mne, eeg_name=eeg_name)
        hypno = sls.predict()   # returns array of stage strings per 30-s epoch

        return self._package_result(hypno, epoch_sec=30.0,
                                    staging_method="yasa", sfreq=sfreq)

    # ══════════════════════════════════════════════════════════════════════════
    #  METHOD 2 — RULE-BASED FALLBACK
    # ══════════════════════════════════════════════════════════════════════════
    def _classify_rule_based(self, raw_mne) -> dict:
        """
        Rule-based staging using spectral criteria per AASM guidelines.

        30-second epochs. Per epoch:
          1. Compute relative band powers (Delta, Theta, Alpha, Sigma, Beta).
          2. Apply decision rules in order:
             Wake  → high alpha or beta (eyes open / movement)
             N3    → high delta (slow-wave sleep)
             N2    → prominent sigma (sleep spindles)
             REM   → moderate theta, low delta, low sigma
             N1    → default (light sleep / transition)
        """
        from scipy.signal import welch

        EPOCH_SEC = 30.0
        sfreq     = raw_mne.info["sfreq"]
        data, _   = raw_mne[:, :]
        n_samp    = data.shape[1]
        ep_samp   = int(EPOCH_SEC * sfreq)
        n_per_seg = min(int(sfreq * 4), ep_samp)
        nyquist   = sfreq / 2.0

        BANDS_RULE = {
            "delta":  (0.5,  4.0),
            "theta":  (4.0,  8.0),
            "alpha":  (8.0,  13.0),
            "sigma":  (11.0, 16.0),   # sleep spindle / sigma band
            "beta":   (16.0, 30.0),
        }

        hypno = []
        for start in range(0, n_samp - ep_samp + 1, ep_samp):
            end     = start + ep_samp
            segment = data[:, start:end]

            # Mean band power across all channels
            bp = {}
            for band, (flo, fhi) in BANDS_RULE.items():
                fhi = min(fhi, nyquist - 0.5)
                if flo >= fhi:
                    bp[band] = 0.0
                    continue
                powers = []
                for ch in segment:
                    f, p = welch(ch, fs=sfreq, nperseg=n_per_seg)
                    mask = (f >= flo) & (f <= fhi)
                    if mask.any():
                        powers.append(float(np.trapz(p[mask], f[mask])))
                bp[band] = float(np.mean(powers)) if powers else 0.0

            total = sum(bp.values()) or 1e-12
            rel   = {k: v / total for k, v in bp.items()}

            # Decision tree (AASM-inspired)
            t = RULE_THRESHOLDS
            if rel["alpha"] > t["wake_alpha_ratio"] or rel["beta"] > 0.20:
                stage = "Wake"
            elif rel["delta"] > t["n3_delta_ratio"]:
                stage = "N3"
            elif rel["sigma"] > t["n2_spindle_thresh"]:
                stage = "N2"
            elif rel["theta"] > t["rem_theta_ratio"] and rel["delta"] < 0.15:
                stage = "REM"
            else:
                stage = "N1"

            hypno.append(stage)

        return self._package_result(hypno, epoch_sec=EPOCH_SEC,
                                    staging_method="rule_based", sfreq=sfreq)

    # ──────────────────────────────────────────────────────────────────────────
    #  PACKAGE RESULT + PLOT
    # ──────────────────────────────────────────────────────────────────────────
    def _package_result(
        self,
        hypno: list[str],
        epoch_sec: float,
        staging_method: str,
        sfreq: float,
    ) -> dict:
        stage_counts = {s: 0 for s in STAGE_ORDER}
        for s in hypno:
            if s in stage_counts:
                stage_counts[s] += 1

        stage_durations = {
            s: round(cnt * epoch_sec / 60, 1)
            for s, cnt in stage_counts.items()
        }

        total_epochs  = len(hypno)
        wake_epochs   = stage_counts.get("Wake", 0)
        sleep_efficiency = (
            round((total_epochs - wake_epochs) / total_epochs * 100, 1)
            if total_epochs else 0.0
        )

        return {
            "staging_method":  staging_method,
            "hypnogram":       hypno,
            "epoch_sec":       epoch_sec,
            "stage_counts":    stage_counts,
            "stage_durations": stage_durations,
            "sleep_efficiency": sleep_efficiency,
            "hypnogram_png":   self._plot_hypnogram(hypno, epoch_sec),
        }

    def _plot_hypnogram(self, hypno: list[str], epoch_sec: float) -> bytes:
        """Render a colour-coded clinical hypnogram as PNG bytes."""
        NAVY  = "#0D1B2A"
        LIGHT = "#E8F4FD"

        times = [i * epoch_sec / 3600 for i in range(len(hypno))]   # hours
        y_vals = [STAGE_Y.get(s, 2) for s in hypno]
        colors_list = [STAGE_COLORS.get(s, "#888") for s in hypno]

        fig, ax = plt.subplots(figsize=(12, 3), facecolor=LIGHT)
        ax.set_facecolor("white")

        for i in range(len(times) - 1):
            ax.fill_between(
                [times[i], times[i + 1]],
                [y_vals[i], y_vals[i]],
                step="post",
                color=colors_list[i],
                alpha=0.85,
            )

        ax.set_yticks(list(STAGE_Y.values()))
        ax.set_yticklabels(list(STAGE_Y.keys()), fontsize=9, color=NAVY)
        ax.set_xlabel("Time (hours)", color=NAVY, fontsize=9)
        ax.set_title("Sleep Hypnogram", color=NAVY,
                     fontsize=11, fontweight="bold")
        ax.tick_params(colors=NAVY, labelsize=8)
        ax.set_xlim(0, max(times) if times else 1)
        ax.set_ylim(-0.5, 4.5)

        # Legend
        patches = [mpatches.Patch(color=STAGE_COLORS[s], label=s)
                   for s in STAGE_ORDER]
        ax.legend(handles=patches, loc="upper right",
                  fontsize=7, ncol=5, framealpha=0.8)

        for spine in ax.spines.values():
            spine.set_edgecolor("#BDD7EE")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                    facecolor=LIGHT)
        plt.close(fig)
        buf.seek(0)
        return buf.read()

    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _check_yasa() -> bool:
        try:
            import yasa  # noqa: F401
            return True
        except ImportError:
            return False
