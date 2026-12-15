
from pathlib import Path
import json
import re

import mne
import pandas as pd


def load_bids_recording(path_bids, subject, session, task, run):
    """
    Load all EMG recordings and available force signals
    for a given BIDS subject, session, task, and run.

    Returns
    -------
    dict
        {
            "recordings": {
                "flexor": {
                    "emg": array,
                    "trig": array or None,
                    "fs_emg": float,
                    "fs_trig": float or None,
                    "channels": DataFrame,
                    "file_emg": Path
                },
                "extensor": {...}
            },
            "force": array or None,
            "fs_force": float or None
        }
    """

    path_bids = Path(path_bids)

    def match_entity(value, requested):
        if value is None:
            return False
        return value.lstrip("0") == str(requested).lstrip("0")

    def get_entities(filename):
        return dict(
            part.split("-", 1)
            for part in filename.split("_")
            if "-" in part
        )

    # Find subject
    subjects = [
        p for p in path_bids.glob("sub-*")
        if p.is_dir() and match_entity(p.name[4:], subject)
    ]

    if len(subjects) != 1:
        raise FileNotFoundError(
            f"Expected one subject {subject}, found {len(subjects)}."
        )

    # Find session
    sessions = [
        p for p in subjects[0].glob("ses-*")
        if p.is_dir() and match_entity(p.name[4:], session)
    ]

    if len(sessions) != 1:
        raise FileNotFoundError(
            f"Expected one session {session}, found {len(sessions)}."
        )

    result = {
        "recordings": {},
        "force": None,
        "fs_force": None,
    }

    # Find all matching EMG recordings
    files_emg = []

    for file in sessions[0].rglob("*_emg.edf"):
        entities = get_entities(file.stem)

        if (
            entities.get("task") == str(task)
            and match_entity(entities.get("run"), run)
        ):
            files_emg.append(file)

    if not files_emg:
        raise FileNotFoundError(
            f"No EMG recordings found for "
            f"sub-{subject}, ses-{session}, "
            f"task-{task}, run-{run}."
        )

    # Load EMG and trigger channels separately
    for file_emg in sorted(files_emg):

        prefix = file_emg.name.removesuffix("_emg.edf")
        entities = get_entities(prefix)

        name = entities["recording"]

        if name in result["recordings"]:
            raise ValueError(
                f"Duplicate recording name: {name}"
            )

        raw = mne.io.read_raw_edf(
            file_emg,
            preload=True,
            verbose=False
        )

        file_channels = file_emg.with_name(
            prefix + "_channels.tsv"
        )

        if not file_channels.exists():
            raise FileNotFoundError(
                f"Channel metadata not found: {file_channels}"
            )

        channels = pd.read_csv(
            file_channels,
            sep="\t"
        )

        if not {"name", "type"}.issubset(channels.columns):
            raise ValueError(
                f"Missing name/type columns in {file_channels.name}"
            )

        channel_types = (
            channels.set_index("name")["type"].str.upper()
        )

        emg_names = [
            ch for ch in raw.ch_names
            if channel_types.get(ch) == "EMG"
        ]

        trig_names = [
            ch for ch in raw.ch_names
            if channel_types.get(ch) in ("TRIG", "TRIGGER")
        ]

        result["recordings"][name] = {
            "emg": raw.get_data(picks=emg_names),
            "trig": (
                raw.get_data(picks=trig_names)
                if trig_names else None
            ),
            "fs_emg": raw.info["sfreq"],
            "fs_trig": (
                raw.info["sfreq"] if trig_names else None
            ),
            "channels": channels,
            "file_emg": file_emg,
        }

    # Find associated physiological recordings
    files_physio = []

    for file in sessions[0].rglob("*_physio.tsv*"):

        if not re.search(
            r"_physio\.tsv(?:\.gz)?$",
            file.name
        ):
            continue

        prefix = re.sub(
            r"_physio\.tsv(?:\.gz)?$",
            "",
            file.name
        )

        entities = get_entities(prefix)

        if (
            entities.get("task") == str(task)
            and match_entity(entities.get("run"), run)
        ):
            files_physio.append((file, prefix))

    # Load force if available
    for file_physio, prefix in sorted(files_physio):

        file_json = file_physio.with_name(
            prefix + "_physio.json"
        )

        if not file_json.exists():
            continue

        with open(file_json, encoding="utf-8") as f:
            metadata = json.load(f)

        columns = metadata.get("Columns", [])

        force_indices = [
            i for i, col in enumerate(columns)
            if "force" in str(col).lower()
        ]

        if not force_indices:
            continue

        physio = pd.read_csv(
            file_physio,
            sep="\t",
            header=None
        )

        if len(columns) != physio.shape[1]:
            raise ValueError(
                f"Column mismatch in {file_physio.name}"
            )

        if result["force"] is not None:
            raise ValueError(
                "Multiple force recordings found. "
                "Force association is ambiguous."
            )

        result["force"] = (
            physio.iloc[:, force_indices].to_numpy().T
        )

        result["fs_force"] = metadata.get(
            "SamplingFrequency"
        )

    return result
