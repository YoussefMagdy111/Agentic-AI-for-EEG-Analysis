

import json
from datetime import datetime
import mne


def extract_edf_metadata(file_path: str) -> dict:

    # Read just the header — preload=False so it's fast
    raw = mne.io.read_raw_edf(file_path, preload=False, verbose=False)

    info = raw.info
    meas_date = info.get("meas_date")

    # Parse date and time safely
    if meas_date is not None:
        try:
            start_date = meas_date.strftime("%Y-%m-%d")
            start_time = meas_date.strftime("%H:%M:%S")
        except Exception:
            start_date = str(meas_date)
            start_time = ""
    else:
        start_date = "Unknown"
        start_time = "Unknown"

    # Subject info
    subject_info = info.get("subject_info") or {}
    patient_id   = subject_info.get("his_id") or subject_info.get("id") or "Unknown"

    sex_map = {0: "Unknown", 1: "Male", 2: "Female"}
    gender  = sex_map.get(subject_info.get("sex", 0), "Unknown")

    birthday = subject_info.get("birthday")
    if birthday:
        try:
            patient_birthdate = birthday.strftime("%Y-%m-%d")
        except Exception:
            patient_birthdate = str(birthday)
    else:
        patient_birthdate = "Unknown"

    # Channel info
    n_channels    = len(raw.ch_names)
    channel_info  = []
    for i, ch_name in enumerate(raw.ch_names):
        ch = info["chs"][i]
        channel_info.append({
            "label":       ch_name,
            "sample_rate": info["sfreq"],
            "type":        mne.channel_type(info, i),
            "unit":        str(ch.get("unit", "")),
        })

    metadata = {
        "patient_id":               patient_id,
        "patient_gender":           gender,
        "patient_birthdate":        patient_birthdate,
        "start_date":               start_date,
        "start_time":               start_time,
        "num_channels":             n_channels,
        "channel_labels":           raw.ch_names,
        "sampling_rate_hz":         info["sfreq"],
        "record_duration_seconds":  round(raw.times[-1], 2) if len(raw.times) > 0 else 0,
        "channel_info":             channel_info,
    }

    raw.close()
    return metadata


# Quick test — run directly: python Patient_Metadata_Agent.py <file.edf>
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python Patient_Metadata_Agent.py <path_to.edf>")
        sys.exit(1)
    meta = extract_edf_metadata(sys.argv[1])
    print(json.dumps(meta, indent=4, default=str))
