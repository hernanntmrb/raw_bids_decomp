"""
Convert original Open Ephys recordings and associated metadata into a BIDS dataset.

Input:
    - Open Ephys recordings and acquisition metadata.
    - Manually provided metadata (auxiliary, muscles, tasks).

Expected directory structure:
    sub-XX/
        ses-XX/
            raw/
                rec-00/
                    Record Node 101/
            auxiliary.txt - label for each auxiliary channel per line [8 channels]
            muscles.txt - label for each thread, e.g., 16 Flexor (rostral) [4 threads]
            tasks.txt - label for each recording containing "pull", "locomotion" or "cheerio"

Output:
    BIDS dataset with recordings, metadata and documentation.
    Original files remain unchanged.
"""
import pyedflib
import re
import json
import uuid
import pandas as pd
from pathlib import Path
from typing import Any, cast
from collections import defaultdict
import gzip
import shutil
import os
import numpy as np

from bids_tools.ds import DatasetJSON, SideJSON, Participants
from bids_tools.verbose import summarize_bids_dataset
from bids_tools.load.oep import oep2edf
from bids_tools.save import split_bids_emg_by_muscle


def assign_channel_descriptions_from_muscles_txt_and_auxiliary_txt(
    dataset_input: Path | str,
    dataset_output: Path | str,
    orientations: dict[str, str],
):
    """
    Assign muscle, electrode, and auxiliary channel metadata to a BIDS dataset.

    Reads muscles.txt and, when ADC channels are present, auxiliary.txt
    from each subject/session in the reference dataset.

    The four lines in muscles.txt correspond, in order, to CH1–CH8,
    CH9–CH16, CH17–CH24, and CH25–CH32. Each line specifies the
    Myomatrix thread starting index, target muscle, and anatomical position.

    Requires exactly CH1–CH32 in every channels.tsv file. If ADC channels
    are present, requires exactly ADC1–ADC8 and eight corresponding entries
    in auxiliary.txt. No auxiliary.txt is required when ADC channels
    are absent.

    Assigns:
        CH channels           -> type EMG, description EMG
        NaN                   -> type MISC, description n/a
        Triggers (.avi)       -> type TRIG, description CAMERA
        Force (left/right)    -> type MISC, description FORCE

    Adds or updates target_muscle, thread, contact, orientation,
    description, and side in channels.tsv, and documents these columns
    in the corresponding channels.json.

    Parameters
    ----------
    dataset_input : Path | str
        Reference dataset root containing muscles.txt and auxiliary.txt.
    dataset_output : Path | str
        Target BIDS dataset root containing channels.tsv files.
    orientations : dict[str, str]
        Subject orientations, indexed by subject ID. Every subject must
        be explicitly specified as PERPENDICULAR or LONGITUDINAL.

    Raises
    ------
    FileNotFoundError
        If a required muscles.txt or auxiliary.txt file is missing.
    ValueError
        If channel counts, assignments, or orientations are invalid.
    """
    dataset_input = Path(dataset_input)
    dataset_output = Path(dataset_output)

    array = [
        [17, 18, 19, 20, 21, 22, 23, 24],
        [9, 10, 11, 12, 13, 14, 15, 16],
        [1, 2, 3, 4, 5, 6, 7, 8],
        [25, 26, 27, 28, 29, 30, 31, 32],
    ]
    thread_starts = [16, 8, 0, 24]

    column_metadata = {
        "target_muscle": {
            "Description": (
                "Muscle from which the electromyographic activity was "
                "recorded. Muscle identity was verified by electrical "
                "stimulation of the muscle belly and observation of "
                "the resulting digit movements."
            ),
            "Levels": {
                "FLEXOR": "Forelimb flexor muscle.",
                "EXTENSOR": "Forelimb extensor muscle.",
            },
        },
        "thread": {
            "Description": (
                "Anatomical position of the recording electrode thread. "
                "Two Myomatrix electrode threads were implanted per muscle."
            ),
            "Levels": {
                "ROSTRAL": "More rostrally positioned electrode thread.",
                "DISTAL": "More distally positioned electrode thread.",
            },
        },
        "contact": {
            "Description": (
                "Identifier of the physical Myomatrix electrode contact "
                "(1–32) corresponding to each acquisition channel."
            ),
        },
        "orientation": {
            "Description": (
                "Orientation of the intramuscular Myomatrix electrode "
                "threads relative to the muscle fibers."
            ),
            "Levels": {
                "PERPENDICULAR": (
                    "Electrode threads positioned parallel to each other "
                    "and perpendicular to the muscle fibers."
                ),
                "LONGITUDINAL": (
                    "Electrode threads positioned in line with each other "
                    "and longitudinally along the muscle fibers."
                ),
            },
        },
        "description": {
            "Description": "Signal recorded by the acquisition channel.",
            "Levels": {
                "EMG": "Intramuscular electromyographic signal.",
                "CAMERA": "Camera synchronization trigger signal.",
                "FORCE": "Force transducer signal.",
            },
        },
        "side": {
            "Description": "Side associated with the recorded force signal.",
            "Levels": {
                "LEFT": "Left force transducer.",
                "RIGHT": "Right force transducer.",
            },
        },
    }

    for subject_dir in sorted(dataset_output.glob("sub-*")):
        if not subject_dir.is_dir():
            continue

        for session_dir in sorted(subject_dir.glob("ses-*")):
            if not session_dir.is_dir():
                continue

            channels_files = sorted(session_dir.rglob("*_channels.tsv"))
            if not channels_files:
                continue

            subject = subject_dir.name
            session = session_dir.name

            if subject not in orientations:
                raise ValueError(
                    f"Missing electrode orientation for {subject}."
                )

            orientation = orientations[subject].upper()
            if orientation not in ("PERPENDICULAR", "LONGITUDINAL"):
                raise ValueError(
                    f"Invalid orientation for {subject}: {orientation}"
                )

            reference_dir = dataset_input / subject / session
            muscle_path = reference_dir / "muscles.txt"
            auxiliary_path = reference_dir / "auxiliary.txt"

            if not muscle_path.is_file():
                raise FileNotFoundError(
                    f"Missing muscle assignments: {muscle_path}"
                )

            muscle_entries = []

            for line in muscle_path.read_text(
                encoding="utf-8"
            ).splitlines():
                if not line.strip():
                    continue

                match = re.fullmatch(
                    r"\s*(\d+)\s+(Flexor|Extensor)\s+"
                    r"\((rostral|distal)\)\s*",
                    line,
                    flags=re.IGNORECASE,
                )

                if not match:
                    raise ValueError(
                        f"Invalid muscle assignment in {muscle_path}: {line}"
                    )

                start, muscle, region = match.groups()
                muscle_entries.append(
                    (int(start), muscle.upper(), region.upper())
                )

            starts = [start for start, _, _ in muscle_entries]

            if len(starts) != 4 or set(starts) != set(thread_starts):
                raise ValueError(
                    f"Expected four unique thread assignments "
                    f"(00, 08, 16, 24) in {muscle_path}. Found: {starts}"
                )

            channel_mapping = {}

            for line_index, (thread_start, muscle, region) in enumerate(
                muscle_entries
            ):
                row_index = thread_starts.index(thread_start)

                for position, contact in enumerate(array[row_index]):
                    channel_number = line_index * 8 + position + 1

                    channel_mapping[channel_number] = {
                        "target_muscle": muscle,
                        "thread": region,
                        "contact": str(contact),
                        "orientation": orientation,
                        "description": "EMG",
                        "side": "n/a",
                        "type": "EMG",
                    }

            for channels_path in channels_files:
                channels = pd.read_csv(
                    str(channels_path),
                    sep="\t",
                    dtype=str,
                    keep_default_na=False,
                )

                if "name" not in channels.columns:
                    raise ValueError(
                        f"Missing 'name' column in {channels_path}"
                    )

                if "type" not in channels.columns:
                    raise ValueError(
                        f"Missing 'type' column in {channels_path}"
                    )

                names = channels["name"].astype(str)

                emg_mask = names.str.fullmatch(r"CH\d+", case=False)
                adc_mask = names.str.fullmatch(r"ADC\d+", case=False)

                emg_numbers = (
                    names.loc[emg_mask]
                    .str.extract(r"(\d+)$")[0]
                    .astype(int)
                )

                adc_numbers = (
                    names.loc[adc_mask]
                    .str.extract(r"(\d+)$")[0]
                    .astype(int)
                )

                if (
                    len(emg_numbers) != 32
                    or sorted(emg_numbers.tolist()) != list(range(1, 33))
                ):
                    raise ValueError(
                        f"Expected exactly CH1–CH32 in {channels_path}. "
                        f"Found: {sorted(emg_numbers.tolist())}"
                    )

                if len(adc_numbers) > 0 and (
                    len(adc_numbers) != 8
                    or sorted(adc_numbers.tolist()) != list(range(1, 9))
                ):
                    raise ValueError(
                        f"Expected exactly ADC1–ADC8 in {channels_path}. "
                        f"Found: {sorted(adc_numbers.tolist())}"
                    )

                for column in (
                    "target_muscle",
                    "thread",
                    "contact",
                    "orientation",
                    "description",
                    "side",
                ):
                    channels[column] = "n/a"

                for idx, channel_number in emg_numbers.items():
                    info = channel_mapping[int(channel_number)]

                    for column, value in info.items():
                        channels.at[idx, column] = value

                if len(adc_numbers) == 8:
                    if not auxiliary_path.is_file():
                        raise FileNotFoundError(
                            f"Missing auxiliary assignments: {auxiliary_path}"
                        )

                    auxiliary_entries = [
                        line.strip()
                        for line in auxiliary_path.read_text(
                            encoding="utf-8"
                        ).splitlines()
                    ]

                    if len(auxiliary_entries) != 8:
                        raise ValueError(
                            f"Expected eight lines in {auxiliary_path}. "
                            f"Found: {len(auxiliary_entries)}"
                        )

                    auxiliary_mapping = {}

                    for channel_number, entry in enumerate(
                        auxiliary_entries, start=1
                    ):
                        if entry.lower() == "nan":
                            info = {
                                "type": "MISC",
                                "description": "n/a",
                                "side": "n/a",
                            }

                        elif re.fullmatch(
                            r"Triggers\s*\(\.avi\)",
                            entry,
                            flags=re.IGNORECASE,
                        ):
                            info = {
                                "type": "TRIG",
                                "description": "CAMERA",
                                "side": "n/a",
                            }

                        else:
                            force_match = re.fullmatch(
                                r"Force\s*\((left|right)\)",
                                entry,
                                flags=re.IGNORECASE,
                            )

                            if not force_match:
                                raise ValueError(
                                    f"Unknown auxiliary assignment "
                                    f"in {auxiliary_path}: {entry}"
                                )

                            info = {
                                "type": "MISC",
                                "description": "FORCE",
                                "side": force_match.group(1).upper(),
                            }

                        auxiliary_mapping[channel_number] = info

                    for idx, channel_number in adc_numbers.items():
                        info = auxiliary_mapping[int(channel_number)]

                        for column, value in info.items():
                            channels.at[idx, column] = value

                assigned_contacts = (
                    channels.loc[emg_mask, "contact"]
                    .astype(int)
                    .tolist()
                )

                if sorted(assigned_contacts) != list(range(1, 33)):
                    raise ValueError(
                        f"Invalid contact assignments in {channels_path}"
                    )

                json_path = channels_path.with_suffix(".json")

                if json_path.is_file():
                    with json_path.open("r", encoding="utf-8") as file:
                        metadata = json.load(file)

                    if not isinstance(metadata, dict):
                        raise ValueError(
                            f"Expected a JSON object in {json_path}"
                        )
                else:
                    metadata = {}

                metadata.update(column_metadata)

                channels.to_csv(
                    str(channels_path),
                    sep="\t",
                    index=False,
                    na_rep="n/a",
                )

                with json_path.open("w", encoding="utf-8") as file:
                    json.dump(
                        metadata,
                        file,
                        indent=4,
                        ensure_ascii=False,
                    )
                    file.write("\n")

                print(f"Updated: {channels_path}")
                print(f"Updated: {json_path}")

def assign_tasks_from_tasks_txt(
    path_input: Path | str,
    path_output: Path | str,
):
    """
    Assign BIDS task labels and chronological run numbers to EDF recordings.

    Reads tasks.txt from each subject/session in path_input. Entries may
    contain three recording identifiers followed by an activity label,
    or only the activity label.

    Activity mapping:
        Pulling                -> pull
        Locomotion / Walking   -> locomotion
        Cheerios               -> cheerios
        Multiple activities    -> other
        Unknown / Grooming/nan -> other

    Run numbers are assigned chronologically within each task and session,
    starting at run-01.

    Renames EDF files and their associated recording-specific BIDS files,
    updating TaskName in the corresponding EMG JSON sidecar.

    Only path_output is modified. path_input is read-only.

    Parameters
    ----------
    path_input : Path | str
        Reference dataset containing sub-XX/ses-XX/tasks.txt.
    path_output : Path | str
        BIDS dataset containing EDF recordings and associated sidecars.

    Raises
    ------
    FileNotFoundError
        If tasks.txt or an expected EMG JSON sidecar is missing.
    ValueError
        If recording counts, task entries, or filenames are invalid.
    FileExistsError
        If a destination filename conflicts with an existing file.
    """
    path_input = Path(path_input)
    path_output = Path(path_output)

    def get_task(label):
        """Classify an activity annotation into a BIDS task category."""
        label = label.strip().lower()

        categories = set()

        if re.search(r"pull", label):
            categories.add("pull")

        if re.search(r"locomotion", label):
            categories.add("locomotion")

        if re.search(r"cheerio", label):
            categories.add("cheerios")

        return next(iter(categories)) if len(categories) == 1 else "other"

    def natural_key(path):
        """Sort filenames numerically rather than lexicographically."""
        return [
            int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", str(path))
        ]

    def replace_entities(prefix, task, run):
        """Update task/run entities while retaining other BIDS entities."""
        entities = [
            entity
            for entity in prefix.split("_")
            if not entity.startswith(("task-", "run-"))
        ]

        entities.extend([f"task-{task}", f"run-{run:02d}"])

        order = {
            "sub": 0,
            "ses": 1,
            "task": 2,
            "acq": 3,
            "ce": 4,
            "rec": 5,
            "dir": 6,
            "run": 7,
            "proc": 8,
            "mod": 9,
            "echo": 10,
            "flip": 11,
            "inv": 12,
            "mt": 13,
            "part": 14,
            "recording": 15,
            "space": 16,
            "split": 17,
            "desc": 18,
        }

        return "_".join(
            sorted(
                entities,
                key=lambda entity: order.get(
                    entity.split("-", 1)[0], 100
                ),
            )
        )

    for subject_dir in sorted(path_output.glob("sub-*")):
        if not subject_dir.is_dir():
            continue

        for session_dir in sorted(subject_dir.glob("ses-*")):
            if not session_dir.is_dir():
                continue

            edf_files = sorted(
                session_dir.rglob("*_emg.edf"),
                key=natural_key,
            )

            if not edf_files:
                continue

            tasks_path = (
                path_input
                / subject_dir.name
                / session_dir.name
                / "tasks.txt"
            )

            if not tasks_path.is_file():
                raise FileNotFoundError(
                    f"Missing task assignments: {tasks_path}"
                )

            task_entries = []

            for line in tasks_path.read_text(
                encoding="utf-8"
            ).splitlines():
                if not line.strip():
                    continue

                # Remove recording identifiers only when present.
                match = re.fullmatch(
                    r"\s*\d+\s+\d+\s+\S+\s+(.+?)\s*",
                    line,
                )

                label = match.group(1) if match else line.strip()
                task_entries.append(get_task(label))

            if len(task_entries) != len(edf_files):
                raise ValueError(
                    f"Recording count mismatch in "
                    f"{subject_dir.name}/{session_dir.name}: "
                    f"{len(task_entries)} task entries versus "
                    f"{len(edf_files)} EDF files."
                )

            run_counts = defaultdict(int)
            rename_plan = []
            json_updates = []

            for edf_path, task in zip(edf_files, task_entries):
                run_counts[task] += 1
                run = run_counts[task]

                match = re.fullmatch(
                    r"(.+?)_emg\.edf",
                    edf_path.name,
                    flags=re.IGNORECASE,
                )

                if match is None:
                    raise ValueError(
                        f"Invalid BIDS EDF filename: {edf_path}"
                    )

                old_prefix = match.group(1)
                new_prefix = replace_entities(old_prefix, task, run)

                associated_files = [
                    file
                    for file in edf_path.parent.iterdir()
                    if file.is_file()
                    and file.name.startswith(old_prefix + "_")
                ]

                emg_json = (
                    edf_path.parent / f"{old_prefix}_emg.json"
                )

                if not emg_json.is_file():
                    raise FileNotFoundError(
                        f"Missing EMG metadata: {emg_json}"
                    )

                with emg_json.open(
                    "r", encoding="utf-8"
                ) as file:
                    metadata = json.load(file)

                if not isinstance(metadata, dict):
                    raise ValueError(
                        f"Expected JSON object in {emg_json}"
                    )

                metadata["TaskName"] = task
                json_updates.append((emg_json, metadata))

                for source in associated_files:
                    destination = source.with_name(
                        new_prefix + source.name[len(old_prefix):]
                    )
                    rename_plan.append((source, destination))

            # Validate every destination before modifying the dataset.
            sources = [source for source, _ in rename_plan]
            destinations = [
                destination for _, destination in rename_plan
            ]

            if len(sources) != len(set(sources)):
                raise ValueError(
                    f"Duplicate source files in {session_dir}"
                )

            if len(destinations) != len(set(destinations)):
                raise ValueError(
                    f"Duplicate destination filenames in {session_dir}"
                )

            source_set = set(sources)

            for source, destination in rename_plan:
                if destination.exists() and destination not in source_set:
                    raise FileExistsError(
                        f"Destination already exists: {destination}"
                    )

            # Rename using temporary filenames to prevent collisions.
            temporary_plan = []

            for source, destination in rename_plan:
                if source == destination:
                    continue

                temporary = source.with_name(
                    f".__bids_task_{uuid.uuid4().hex}__"
                    f"{source.name}"
                )

                source.rename(temporary)
                temporary_plan.append((temporary, destination))

            for temporary, destination in temporary_plan:
                temporary.rename(destination)

            # Update JSON metadata at its final location.
            destination_lookup = dict(rename_plan)

            for json_path, metadata in json_updates:
                final_path = destination_lookup.get(
                    json_path, json_path
                )

                with final_path.open(
                    "w", encoding="utf-8"
                ) as file:
                    json.dump(
                        metadata,
                        file,
                        indent=4,
                        ensure_ascii=False,
                    )
                    file.write("\n")

            print(
                f"Updated {len(edf_files)} recordings: "
                f"{subject_dir.name}/{session_dir.name}"
            )
            print(f"Task counts: {dict(run_counts)}")

def reorder_bids_emg_channels_by_array(path_bids):
    """
    Reorder muscle-specific BIDS EMG EDF channels by physical array layout.

    Physical array rows are defined from connector to electrode end.
    Output order is DISTAL then ROSTRAL, each end to connector.

    - Reorder EDF signals and their signal headers.
    - Rename EMG channels to physical contact numbers.
    - Reorder _channels.tsv rows identically.
    - Preserve original channel names in OpenEphysChannel.
    - Remove the contact column, keeping name first.
    - Update _channels.json column descriptions.
    - Keep TRIG channels last and unchanged.
    - Validate EDF/TSV channel alignment.

    Only modifies path_bids (use DATA_OUTPUT).
    """

    path_bids = Path(path_bids)
    if not path_bids.is_dir():
        raise NotADirectoryError(path_bids)

    # Physical array: connector -> end (MATLAB definition).
    array = [
        [17, 18, 19, 20, 21, 22, 23, 24],
        [9, 10, 11, 12, 13, 14, 15, 16],
        [1, 2, 3, 4, 5, 6, 7, 8],
        [25, 26, 27, 28, 29, 30, 31, 32],
    ]

    # Output order: end -> connector.
    contact_order = [
        contact
        for row in array
        for contact in reversed(row)
    ]
    contact_position = {
        contact: position
        for position, contact in enumerate(contact_order)
    }

    if len(contact_position) != sum(map(len, array)):
        raise ValueError("Duplicate contacts in array layout.")

    processed = 0
    unchanged = 0

    for edf_path in sorted(path_bids.rglob("*_emg.edf")):
        stem = edf_path.name.removesuffix("_emg.edf")

        if not any(
            part.startswith("recording-")
            for part in stem.split("_")
        ):
            continue

        channels_path = edf_path.with_name(stem + "_channels.tsv")
        channels_json_path = edf_path.with_name(stem + "_channels.json")

        if not channels_path.is_file():
            raise FileNotFoundError(channels_path)

        channels = pd.read_csv(
            channels_path, sep="\t",
            keep_default_na=False, dtype=str
        )

        # Already converted.
        if (
            "contact" not in channels.columns
            and "OpenEphysChannel" in channels.columns
        ):
            unchanged += 1
            print(f"Unchanged: {edf_path.relative_to(path_bids)}")
            continue

        required = {"name", "type", "thread", "contact"}
        if not required.issubset(channels.columns):
            raise ValueError(
                f"Missing columns in {channels_path}: "
                f"{required - set(channels.columns)}"
            )

        types = channels["type"].str.strip().str.upper()
        threads = channels["thread"].str.strip().str.upper()

        emg_mask = types.eq("EMG")
        trig_mask = types.eq("TRIG")

        if (~(emg_mask | trig_mask)).any():
            raise ValueError(
                f"Unexpected channel types: {channels_path}"
            )

        if not emg_mask.any():
            raise ValueError(f"No EMG channels: {channels_path}")

        if (~threads[emg_mask].isin({"DISTAL", "ROSTRAL"})).any():
            raise ValueError(
                f"Unknown EMG thread: {channels_path}"
            )

        contacts = pd.to_numeric(
            channels.loc[emg_mask, "contact"],
            errors="raise"
        )

        if contacts.isna().any() or (contacts % 1 != 0).any():
            raise ValueError(
                f"Invalid contact numbers: {channels_path}"
            )

        contacts = contacts.astype(int)

        if not contacts.isin(contact_position).all():
            invalid = contacts[~contacts.isin(contact_position)].tolist()
            raise ValueError(
                f"Contacts absent from array layout: {invalid}"
            )

        if contacts.duplicated().any():
            raise ValueError(
                f"Duplicate physical contacts: {channels_path}"
            )

        # Sort by thread first, then physical position within array.
        emg_rows = channels.loc[emg_mask].copy()
        emg_rows["_thread_order"] = threads[emg_mask].map(
            {"DISTAL": 0, "ROSTRAL": 1}
        )
        emg_rows["_contact_order"] = contacts.map(contact_position)

        emg_indices = emg_rows.sort_values(
            ["_thread_order", "_contact_order"],
            kind="stable"
        ).index.tolist()

        trig_indices = channels.index[trig_mask].tolist()
        new_order = emg_indices + trig_indices

        # Build new channel metadata.
        updated = channels.copy()
        updated["OpenEphysChannel"] = "n/a"

        updated.loc[emg_mask, "OpenEphysChannel"] = (
            channels.loc[emg_mask, "name"]
        )
        updated.loc[emg_mask, "name"] = contacts.astype(str)

        updated = updated.iloc[new_order].copy()
        updated = updated.drop(columns=["contact"])
        updated = updated.reset_index(drop=True)

        # Keep name first and OpenEphysChannel in contact's old position.
        original_columns = list(channels.columns)
        original_columns[
            original_columns.index("contact")
        ] = "OpenEphysChannel"
        updated = updated[
            ["name"] + [
                col for col in original_columns if col != "name"
            ]
        ]

        # Update JSON definitions.
        channels_json = None
        if channels_json_path.is_file():
            with open(channels_json_path, encoding="utf-8") as f:
                channels_json = json.load(f)

            if not isinstance(channels_json, dict):
                raise ValueError(
                    f"Invalid channels JSON: {channels_json_path}"
                )

            channels_json.pop("contact", None)
            channels_json["OpenEphysChannel"] = {
                "Description": (
                    "Original Open Ephys channel identifier "
                    "before physical contact reordering."
                )
            }
            channels_json["name"] = {
                "Description": (
                    "Physical array contact number for EMG channels; "
                    "original identifier for trigger channels."
                )
            }

        token = uuid.uuid4().hex

        temp_edf = edf_path.with_name(f".{stem}.{token}.edf")
        temp_tsv = channels_path.with_name(f".{stem}.{token}.tsv")
        temp_json = channels_json_path.with_name(
            f".{stem}.{token}.json"
        )

        replacements = [
            (temp_edf, edf_path),
            (temp_tsv, channels_path),
        ]
        if channels_json is not None:
            replacements.append((temp_json, channels_json_path))

        backups = []

        try:
            with pyedflib.EdfReader(str(edf_path)) as reader:
                if reader.signals_in_file != len(channels):
                    raise ValueError(
                        f"EDF/TSV channel count mismatch: {edf_path}"
                    )

                if reader.getSignalLabels() != channels["name"].tolist():
                    raise ValueError(
                        f"EDF/TSV original label mismatch: {edf_path}"
                    )

                headers = reader.getSignalHeaders()
                file_header = reader.getHeader()

                selected_headers = []
                signals = []

                for new_idx, old_idx in enumerate(new_order):
                    header = headers[old_idx].copy()
                    header["label"] = updated.iloc[new_idx]["name"]

                    selected_headers.append(header)
                    signals.append(
                        reader.readSignal(old_idx, digital=True)
                    )

                with pyedflib.EdfWriter(
                    str(temp_edf),
                    len(new_order),
                    file_type=pyedflib.FILETYPE_EDFPLUS
                ) as writer:
                    writer.setHeader(
                        cast(dict[str, Any], file_header)
                    )
                    writer.setSignalHeaders(
                        cast(list[dict[str, Any]], selected_headers)
                    )
                    writer.writeSamples(signals, digital=True)

            updated.to_csv(
                temp_tsv, sep="\t", index=False, na_rep="n/a"
            )

            if channels_json is not None:
                with open(temp_json, "w", encoding="utf-8") as f:
                    json.dump(
                        channels_json, f,
                        indent=2, ensure_ascii=False
                    )

            # Validate that EDF and TSV have identical channel order.
            with pyedflib.EdfReader(str(temp_edf)) as check:
                if check.signals_in_file != len(updated):
                    raise IOError(
                        f"Incorrect output channel count: {temp_edf}"
                    )

                if check.getSignalLabels() != updated["name"].tolist():
                    raise IOError(
                        f"EDF/TSV channel order mismatch: {temp_edf}"
                    )

            # Back up originals and replace as one logical operation.
            for _, original in replacements:
                backup = original.with_name(
                    f".{original.name}.{token}.backup"
                )
                shutil.copy2(original, backup)
                backups.append((backup, original))

            replaced = []
            try:
                for temporary, original in replacements:
                    os.replace(temporary, original)
                    replaced.append(original)
            except Exception:
                for backup, original in backups:
                    if original in replaced:
                        shutil.copy2(backup, original)
                raise

            processed += 1
            print(
                f"Reordered: {edf_path.relative_to(path_bids)} "
                f"({len(emg_indices)} EMG"
                + (
                    f" + {len(trig_indices)} TRIG)"
                    if trig_indices else ")"
                )
            )

        finally:
            for temporary, _ in replacements:
                temporary.unlink(missing_ok=True)
            for backup, _ in backups:
                backup.unlink(missing_ok=True)

    print(
        f"\nFinished: {processed} reordered, "
        f"{unchanged} already converted."
    )

def reorder_bids_force_channels(path_bids):
    """
    Reorder BIDS force recordings so LEFT always precedes RIGHT.

    - Process muscle-split force _physio.tsv.gz files.
    - Reorder data columns and _physio.json Columns identically.
    - Preserve sampling frequency, units and channel metadata.
    - Keep other columns after LEFT and RIGHT, in their original order.
    - Skip files already correctly ordered.
    - Validate data/metadata consistency before replacing originals.

    Modifies only path_bids (use DATA_OUTPUT).
    """
    path_bids = Path(path_bids)

    if not path_bids.is_dir():
        raise NotADirectoryError(path_bids)

    processed = 0
    unchanged = 0

    for tsv_path in sorted(path_bids.rglob("*_physio.tsv.gz")):
        stem = tsv_path.name.removesuffix("_physio.tsv.gz")

        # Only process force recordings.
        if "recording-force" not in stem.split("_"):
            continue

        json_path = tsv_path.with_name(stem + "_physio.json")

        if not json_path.is_file():
            raise FileNotFoundError(json_path)

        with open(json_path, encoding="utf-8") as f:
            metadata = json.load(f)

        columns = metadata.get("Columns")

        if not isinstance(columns, list):
            raise ValueError(f"Missing Columns: {json_path}")

        if len(columns) != len(set(columns)):
            raise ValueError(f"Duplicate column names: {json_path}")

        # Identify channels by their metadata names.
        left = [
            i for i, name in enumerate(columns)
            if str(name).strip().lower() == "force_left"
        ]
        right = [
            i for i, name in enumerate(columns)
            if str(name).strip().lower() == "force_right"
        ]

        if len(left) != 1 or len(right) != 1:
            raise ValueError(
                f"Expected one force_left and one force_right: "
                f"{json_path}"
            )

        # LEFT first, RIGHT second, remaining columns unchanged.
        force_indices = left + right
        remaining = [
            i for i in range(len(columns))
            if i not in force_indices
        ]
        new_order = force_indices + remaining

        if new_order == list(range(len(columns))):
            unchanged += 1
            print(f"Unchanged: {tsv_path.relative_to(path_bids)}")
            continue

        token = uuid.uuid4().hex
        temp_tsv = tsv_path.with_name(
            f".{stem}.{token}.tsv.gz"
        )
        temp_json = json_path.with_name(
            f".{stem}.{token}.json"
        )

        replacements = [
            (temp_tsv, tsv_path),
            (temp_json, json_path),
        ]
        backups = []

        try:
            # BIDS physio TSV files contain no header row.
            with gzip.open(tsv_path, "rt", encoding="utf-8") as f:
                data = np.loadtxt(f, delimiter="\t", ndmin=2)

            if data.shape[1] != len(columns):
                raise ValueError(
                    f"Data/metadata column count mismatch: {tsv_path}"
                )

            reordered_data = data[:, new_order]

            # Reorder metadata Columns and channel descriptions.
            new_columns = [columns[i] for i in new_order]

            updated_metadata = metadata.copy()
            updated_metadata["Columns"] = new_columns

            # Keep column-specific JSON entries in the same order.
            channel_metadata = {
                name: updated_metadata.pop(name)
                for name in columns
                if name in updated_metadata
            }

            for name in new_columns:
                if name in channel_metadata:
                    updated_metadata[name] = channel_metadata[name]

            with gzip.open(
                temp_tsv, "wt", encoding="utf-8"
            ) as f:
                np.savetxt(
                    f, reordered_data,
                    delimiter="\t", fmt="%.10g"
                )

            with open(temp_json, "w", encoding="utf-8") as f:
                json.dump(
                    updated_metadata, f,
                    indent=2, ensure_ascii=False
                )

            # Validate output dimensions and metadata.
            with gzip.open(
                temp_tsv, "rt", encoding="utf-8"
            ) as f:
                check = np.loadtxt(
                    f, delimiter="\t", ndmin=2
                )

            if check.shape != reordered_data.shape:
                raise IOError(
                    f"Incorrect output dimensions: {temp_tsv}"
                )

            with open(temp_json, encoding="utf-8") as f:
                check_metadata = json.load(f)

            if check_metadata["Columns"] != new_columns:
                raise IOError(
                    f"Incorrect output column order: {temp_json}"
                )

            # Back up originals before replacing.
            for _, original in replacements:
                backup = original.with_name(
                    f".{original.name}.{token}.backup"
                )
                shutil.copy2(original, backup)
                backups.append((backup, original))

            replaced = []
            try:
                for temporary, original in replacements:
                    os.replace(temporary, original)
                    replaced.append(original)
            except Exception:
                for backup, original in backups:
                    if original in replaced:
                        shutil.copy2(backup, original)
                raise

            processed += 1
            print(
                f"Reordered: {tsv_path.relative_to(path_bids)} "
                f"({' -> '.join(new_columns)})"
            )

        finally:
            for temporary, _ in replacements:
                temporary.unlink(missing_ok=True)
            for backup, _ in backups:
                backup.unlink(missing_ok=True)

    print(
        f"\nFinished: {processed} force recordings reordered, "
        f"{unchanged} already ordered."
    )

if __name__ == "__main__":
    DATA_INPUT = Path(r"D:\DATABASES\202507_BDelgado_MURodents")
    DATA_OUTPUT = Path(r"D:\DATABASES\MURodents")  # to then save ito input too

    DATASET_DESCRIPTION = DatasetJSON(
        Name="MURodents",
        Keywords=[
            "motor unit",
            "rat",
            "electromyography",
            "intramuscular",
            "high-density",
            "motor control",
            "neuroscience",
        ],
        CitationAuthors=[
            {"given-names": "Blanca", "family-names": "Delgado Bonet", "orcid": "0000-0003-4635-3541"},
            {"given-names": "Guillermo", "family-names": "García Alias", "orcid": "0000-0003-0197-0503"},
            {"given-names": "Jaime", "family-names": "Ibáñez Pereda", "orcid": "0000-0001-8439-151X"},
        ],
        CitationDate="2026-11-18",
        DatasetVersion="0.1.0",
        DatasetType="raw",
        EthicsApprovals=["CEEAH 3371"],
        ReadmeOverview="MURodents is a dataset of high-density electromyography (EMG) recordings from awake, behaving "
                       "rats. The reliability of motor unit decomposition has been assessed through manual decomposition "
                       "and comparison with established physiological findings. This supports the extraction of "
                       "physiological information from multiple simultaneously active motor units during voluntary "
                       "isometric contractions, using a methodology comparable to established approaches in human motor "
                       "unit research. Additionally, the dataset includes dynamic tasks with varying levels of muscle "
                       "activity, providing opportunities to advance motor unit decomposition under more challenging "
                       "conditions.\n\n"
                       "This dataset contains the complete collection of recordings and will initially remain private. "
                       "Smaller, task-specific subsets will be released publicly separately.",
        ReadmeModalities=[
            "Electromyography: High-density intramuscular EMG was recorded from forelimb flexor and extensor "
            "muscles using Myomatrix electrode arrays developed by CAMBER. Each array consisted of four flexible threads"
            " with eight recording contacts per thread (32 channels), with two threads implanted in each muscle. A "
            "reference/ground electrode was secured to the skull. Signals were acquired using an Open Ephys system with "
            "Intan amplifiers at a sampling frequency of 20 kHz.",
            "Force: Pulling force was recorded during voluntary isometric contractions using a force sensor integrated "
            "into a custom-built platform. Force recordings are available for a subset of sessions.",
            "Video: Animal behavior was recorded during selected experimental sessions to document task performance and "
            "provide context for interpreting muscle activity. Video recordings are available for a subset of sessions."
        ],
    )

    PARTICIPANTS = Participants(
        participant_id=["sub-02", "sub-04", "sub-05", "sub-09", "sub-10", "sub-11"],
        species=["rattus norvegicus"]*6,
        strain=["LE"]*6,
        sex=["F"]*6,
        age=[9, 9, 9, 10, 10, 10],
        weight=[205, 235, 235, 263, 265, 250]
    )
    PARTICIPANTS.metadata_participant["age"]["Description"] = "Age at the time of surgery"
    PARTICIPANTS.metadata_participant["age"]["Units"] = "weeks"
    PARTICIPANTS.metadata_participant["weight"]["Description"] = "Body weight measured before surgery"
    PARTICIPANTS.metadata_participant["weight"]["Units"] = "g"

    METADATA = SideJSON(
        TaskName="undefined",  # specified after loading data
        RecordingType="continuous",
        EMGPlacementScheme="ChannelSpecific",
        EMGGround="Circular Myomatrix electrode electrically "
                     "connected to a stainless-steel screw anchored to the skull, "
                     "with the assembly secured under dental cement.",
        EMGReference="Short-circuited to ground as default in the Intan headstage.",
        PowerLineFrequency=50,
        SamplingFrequency=0,  # to be extracted from files
        HardwareFilters={},  # to be extracted from files
        SoftwareFilters=None,
        InterelectrodeDistance=0.3,
        InstitutionName="Universidad de Zaragoza & Universidad Autónoma de Barcelona"
    )

    oep2edf(DATA_INPUT, DATA_OUTPUT, [2, 4, 5, 9, 10, 11], [1], DATASET_DESCRIPTION, PARTICIPANTS, METADATA)
    assign_channel_descriptions_from_muscles_txt_and_auxiliary_txt(
        DATA_INPUT,
        DATA_OUTPUT,
        orientations = {
            "sub-02": "PERPENDICULAR",
            "sub-04": "LONGITUDINAL",
            "sub-05": "LONGITUDINAL",
            "sub-09": "LONGITUDINAL",
            "sub-10": "LONGITUDINAL",
            "sub-11": "LONGITUDINAL",
        }
    )
    assign_tasks_from_tasks_txt(DATA_INPUT, DATA_OUTPUT)
    split_bids_emg_by_muscle(DATA_OUTPUT)
    reorder_bids_emg_channels_by_array(DATA_OUTPUT)
    reorder_bids_force_channels(DATA_OUTPUT)
    DATASET_DESCRIPTION.update_readme(
        DATA_OUTPUT,
        structure_notes=(
            "EMG channels are identified by their physical electrode contact numbers, "
            "while their original Open Ephys channel identifiers are preserved in the "
            "`OpenEphysChannel` column of the corresponding `_channels.tsv` files. "
            "Both the EDF signals and their channel metadata follow the same ordering: "
            "DISTAL threads precede ROSTRAL threads, and within each thread, contacts "
            "are arranged from the electrode end towards the connector (that is, from"
            "most distal to most rostral contacts when threads are aligned longitudinally). "
            "Trigger channels, when present, are placed after the EMG channels."
        )
    )

    DATASET_DESCRIPTION.update_readme(DATA_OUTPUT)
    summarize_bids_dataset(DATA_OUTPUT)
    # NOTE: I REMOVED BIDS VALIDATION BECAUSE IT WAS OUT OF DATE (bids-validator.deno.exe).
    exit(0)
