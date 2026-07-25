

from __future__ import annotations

from typing import Optional

import numpy as np
import streamlit as st


def render_waveform_viewer(
    raw_mne,
    full_summary: dict,
    max_channels: int = 20,
    default_window_sec: float = 10.0,
) -> Optional[dict]:
    """
    Render the interactive waveform viewer.

    Parameters
    ----------
    raw_mne            : mne.io.Raw — preprocessed recording
    full_summary       : dict from EEGAgent.analyze()
    max_channels       : cap displayed channels (default 20)
    default_window_sec : initial time window width in seconds

    Returns
    -------
    Optional[dict] — re-analysed EEG summary for the selected epoch,
                     or None if the user hasn't selected a window yet.
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        st.error("Plotly not installed. Run: pip install plotly")
        return None

    st.subheader("📈 Interactive EEG Waveform Viewer")
    st.caption(
        "Zoom in and select a time window to re-run analysis on that epoch."
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    data, times = raw_mne[:, :]
    sfreq       = raw_mne.info["sfreq"]
    ch_names    = raw_mne.ch_names[:max_channels]
    data        = data[:max_channels]
    n_ch        = len(ch_names)
    duration    = float(times[-1])

    # ── Controls ──────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        window_sec = st.slider(
            "Display window (seconds)",
            min_value=2.0,
            max_value=min(60.0, duration),
            value=min(default_window_sec, duration),
            step=1.0,
            key="wv_window",
        )
    with col2:
        start_sec = st.slider(
            "Start time (seconds)",
            min_value=0.0,
            max_value=max(0.0, duration - window_sec),
            value=0.0,
            step=1.0,
            key="wv_start",
        )
    with col3:
        scale = st.selectbox(
            "Amplitude scale",
            ["Auto", "×0.5", "×1", "×2", "×5"],
            index=0,
            key="wv_scale",
        )

    end_sec   = min(start_sec + window_sec, duration)
    start_idx = int(start_sec * sfreq)
    end_idx   = int(end_sec   * sfreq)

    window_data  = data[:, start_idx:end_idx]
    window_times = times[start_idx:end_idx]

    # Down-sample for rendering performance (target ~2000 points per channel)
    max_pts     = 2000
    n_pts       = window_data.shape[1]
    decimate    = max(1, n_pts // max_pts)
    plot_data   = window_data[:, ::decimate]
    plot_times  = window_times[::decimate]

    # Amplitude scaling
    scale_map = {"Auto": None, "×0.5": 0.5, "×1": 1.0, "×2": 2.0, "×5": 5.0}
    amp_scale = scale_map[scale]
    if amp_scale is None:
        # Per-channel auto normalise
        ch_stds = np.std(plot_data, axis=1, keepdims=True)
        ch_stds[ch_stds == 0] = 1
        plot_data_norm = plot_data / ch_stds
    else:
        plot_data_norm = plot_data * amp_scale

    
    NAVY  = "#0D1B2A"
    TEAL  = "#1B6CA8"
    LIGHT = "#F0F4F8"

    
    spacing = 4.0
    offsets = np.arange(n_ch) * spacing

    fig = go.Figure()

    # Epileptiform event markers in this window
    events_in_window = [
        ev for ev in full_summary.get("epileptiform_events", [])
        if ev.get("time_sec") is not None
        and start_sec <= ev["time_sec"] <= end_sec
    ]

    for i, ch_name in enumerate(ch_names):
        trace_y = plot_data_norm[i] + offsets[i]
        fig.add_trace(go.Scatter(
            x=plot_times,
            y=trace_y,
            mode="lines",
            name=ch_name,
            line=dict(width=0.8, color=TEAL),
            hovertemplate=f"<b>{ch_name}</b><br>t=%{{x:.3f}}s<extra></extra>",
        ))

    
    for ev in events_in_window:
        ev_color = "red" if ev["type"] in ("spike", "sharp_wave") else "orange"
        fig.add_vline(
            x=ev["time_sec"],
            line=dict(color=ev_color, width=1, dash="dash"),
            annotation_text=ev["type"],
            annotation_font=dict(size=8, color=ev_color),
        )

    
    for i, ch_name in enumerate(ch_names):
        bad_set = set(full_summary.get("bad_channels", []))
        color   = "red" if ch_name in bad_set else NAVY
        fig.add_annotation(
            x=plot_times[-1],
            y=float(offsets[i]),
            text=f"<b>{ch_name}</b>",
            showarrow=False,
            xanchor="left",
            font=dict(size=8, color=color),
            xref="x", yref="y",
        )

    fig.update_layout(
        height=max(400, n_ch * 40),
        plot_bgcolor=LIGHT,
        paper_bgcolor="white",
        font=dict(color=NAVY, size=10),
        showlegend=False,
        xaxis=dict(
            title="Time (s)",
            gridcolor="#BDD7EE",
            range=[start_sec, end_sec],
        ),
        yaxis=dict(
            title="",
            showticklabels=False,
            gridcolor="#BDD7EE",
        ),
        margin=dict(l=20, r=120, t=30, b=40),
        title=dict(
            text=(f"Channels {1}–{n_ch}  |  "
                  f"{start_sec:.1f}–{end_sec:.1f} s  |  "
                  f"↓{decimate}× decimated"),
            font=dict(size=12, color=NAVY),
        ),
    )

    st.plotly_chart(fig, use_container_width=True)

    
    st.divider()
    st.subheader("🔁 Re-analyse selected epoch")
    col_a, col_b = st.columns([3, 1])
    with col_a:
        st.info(
            f"Selected window: **{start_sec:.1f} s → {end_sec:.1f} s** "
            f"({window_sec:.0f} seconds, {n_ch} channels)"
        )
    with col_b:
        rerun = st.button("▶ Analyse this epoch", type="primary", key="wv_rerun")

    if rerun:
        with st.spinner("Analysing epoch…"):
            epoch_summary = _analyse_epoch(
                raw_mne, start_sec=start_sec, end_sec=end_sec
            )
        if epoch_summary:
            st.success("✅ Epoch analysis complete")
            return epoch_summary

    return None



def _analyse_epoch(raw_mne, start_sec: float, end_sec: float) -> Optional[dict]:
    """
    Run a fast analysis on a cropped segment of the recording.
    Does NOT re-run ICA (too slow for interactive use).
    Returns the same keys as EEGAgent.analyze() minus psd_png and ica info.
    """
    try:
        import mne
        from scipy.signal import welch, find_peaks

        raw_crop = raw_mne.copy().crop(tmin=start_sec, tmax=end_sec)
        data, times = raw_crop[:, :]
        sfreq       = raw_crop.info["sfreq"]

        BANDS = {
            "Delta": (0.5, 4.0), "Theta": (4.0, 8.0), "Alpha": (8.0, 13.0),
            "Beta": (13.0, 30.0), "Gamma": (30.0, 100.0),
        }
        n_per_seg = min(int(sfreq * 4), data.shape[1])
        nyquist   = sfreq / 2.0

        band_power = {}
        for band, (flo, fhi) in BANDS.items():
            fhi = min(fhi, nyquist - 0.5)
            if flo >= fhi:
                band_power[band] = 0.0
                continue
            powers = []
            for ch_data in data:
                f, p = welch(ch_data, fs=sfreq, nperseg=n_per_seg)
                mask = (f >= flo) & (f <= fhi)
                powers.append(float(np.trapz(p[mask], f[mask])))
            band_power[band] = float(np.mean(powers))

        total = sum(band_power.values()) or 1.0
        band_power_relative = {b: round(v / total, 4)
                                for b, v in band_power.items()}

        global_mean = np.mean(data)
        global_std  = np.std(data)
        threshold   = global_mean + 2 * global_std

        channel_stats = []
        total_peaks   = 0
        for i, ch_name in enumerate(raw_crop.ch_names):
            ch_data = data[i]
            peaks   = int(np.sum(ch_data > threshold))
            total_peaks += peaks
            channel_stats.append({
                "channel": ch_name,
                "mean":    round(float(np.mean(ch_data)), 8),
                "std":     round(float(np.std(ch_data)),  8),
                "peaks":   peaks,
            })
        channel_stats.sort(key=lambda x: x["peaks"], reverse=True)

        return {
            "epoch_start_sec":    start_sec,
            "epoch_end_sec":      end_sec,
            "channels":           len(raw_crop.ch_names),
            "channel_names":      raw_crop.ch_names,
            "duration_sec":       round(end_sec - start_sec, 2),
            "sampling_rate":      sfreq,
            "mean_activity":      float(global_mean),
            "band_power":         band_power,
            "band_power_relative":band_power_relative,
            "channel_stats":      channel_stats,
            "peaks_detected":     total_peaks,
            "ica_excluded":       [],
            "artifacts_removed":  False,
            "bad_channels":       [],
            "epileptiform_events": [],
            "seizure_risk":        "unknown",
            "epoch_band_power":    [],
            "alpha_peak_freq":     None,
            "psd_png":             None,
        }
    except Exception as e:
        st.error(f"Epoch analysis failed: {e}")
        return None
