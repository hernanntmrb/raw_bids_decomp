def split_bids_emg_by_muscle(path_bids):
    """
    Split combined EMG EDF recordings into muscle-specific recordings.

    - Identify muscles from target_muscle in _channels.tsv.
    - Create one EDF per muscle, including TRIG channels when present.
    - Create matching _channels.tsv, _channels.json and _emg.json sidecars.
    - Identify force channels using description=FORCE and side=LEFT/RIGHT.
    - Export force to _physio.tsv.gz, ordered LEFT then RIGHT.
    - Document force channel names, original sources and units in JSON.
    - Preserve all existing columns in muscle-specific _channels.tsv files.
    - Warn about unused channels.
    - Remove the original combined EDF and associated sidecars after
      successful creation of replacement files.

    BIDS filename entity order:
        sub-*_ses-*_task-*_run-*_recording-*_emg.edf

    Modifies only path_bids. Call on DATA_OUTPUT, not DATA_INPUT.
    """

    import re
    import json
    import warnings
    import pyedflib
    import shutil
    import gzip
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from typing import Any, cast

    path_bids = Path(path_bids)

    if not path_bids.is_dir():
        raise NotADirectoryError(path_bids)

    edf_files = sorted(path_bids.rglob("*_emg.edf"))
    processed = 0

    for edf_path in edf_files:
        stem = edf_path.name.removesuffix("_emg.edf")

        if re.search(r"(?:^|_)recording-", stem):
            continue

        channels_path = edf_path.with_name(stem + "_channels.tsv")
        channels_json_path = edf_path.with_name(stem + "_channels.json")
        json_path = edf_path.with_name(stem + "_emg.json")

        if not channels_path.is_file() or not json_path.is_file():
            raise FileNotFoundError(f"Missing sidecar: {edf_path}")

        channels = pd.read_csv(
            channels_path, sep="\t", keep_default_na=False
        )

        with open(json_path, encoding="utf-8") as f:
            metadata = json.load(f)

        required = {
            "name", "type", "target_muscle",
            "description", "side", "units"
        }
        if not required.issubset(channels.columns):
            raise ValueError(
                f"Missing columns: {required - set(channels.columns)}"
            )

        types = channels["type"].astype(str).str.strip().str.upper()
        muscles = channels["target_muscle"].astype(str).str.strip()
        descriptions = channels["description"].astype(str).str.strip().str.upper()
        sides = channels["side"].astype(str).str.strip().str.upper()

        emg_mask = types.eq("EMG")
        trig_mask = types.eq("TRIG")
        force_mask = types.eq("MISC") & descriptions.eq("FORCE")

        invalid = {"", "n/a", "na", "none", "nan"}
        if (emg_mask & muscles.str.lower().isin(invalid)).any():
            raise ValueError(
                f"Unassigned EMG channels: {channels_path}"
            )

        muscle_names = list(muscles[emg_mask].unique())
        trig_indices = np.flatnonzero(trig_mask.to_numpy()).tolist()

        if not muscle_names:
            raise ValueError(f"No muscles found: {edf_path}")

        # Sort force channels LEFT -> RIGHT, regardless of ADC number.
        force_indices = []
        for side in ("LEFT", "RIGHT"):
            matches = np.flatnonzero(
                (force_mask & sides.eq(side)).to_numpy()
            ).tolist()

            if len(matches) > 1:
                raise ValueError(
                    f"Multiple FORCE channels for {side}: {edf_path}"
                )

            force_indices.extend(matches)

        if force_mask.sum() != len(force_indices):
            raise ValueError(
                f"FORCE channels with missing/invalid side: {edf_path}"
            )

        accounted = emg_mask | trig_mask | force_mask
        if (~accounted).any():
            unknown = channels.loc[~accounted, "name"].tolist()
            warnings.warn(
                f"Skipping {len(unknown)} unclassified channels "
                f"in {edf_path.name}: {', '.join(unknown)}",
                stacklevel=2
            )

        def make_prefix(label):
            entity = re.sub(r"[^a-zA-Z0-9]", "", label).lower()
            if not entity:
                raise ValueError(f"Invalid recording label: {label}")

            parts = stem.split("_")
            parts.append(f"recording-{entity}")
            return "_".join(parts)

        muscle_groups = {}
        for muscle in muscle_names:
            emg_indices = np.flatnonzero(
                (emg_mask & muscles.eq(muscle)).to_numpy()
            ).tolist()

            muscle_groups[muscle] = {
                "prefix": make_prefix(muscle),
                "indices": sorted(emg_indices + trig_indices),
                "n_emg": len(emg_indices),
            }

        prefixes = [g["prefix"] for g in muscle_groups.values()]
        if len(prefixes) != len(set(prefixes)):
            raise ValueError(
                f"Duplicate recording entities: {edf_path}"
            )

        if force_indices and make_prefix("force") in prefixes:
            raise ValueError(
                f"Force entity conflicts with muscle: {edf_path}"
            )

        planned = []
        for group in muscle_groups.values():
            prefix = group["prefix"]
            planned.extend([
                edf_path.with_name(prefix + "_emg.edf"),
                edf_path.with_name(prefix + "_channels.tsv"),
                edf_path.with_name(prefix + "_emg.json"),
            ])
            if channels_json_path.is_file():
                planned.append(
                    edf_path.with_name(prefix + "_channels.json")
                )

        if force_indices:
            force_prefix = make_prefix("force")
            planned.extend([
                edf_path.with_name(force_prefix + "_physio.tsv.gz"),
                edf_path.with_name(force_prefix + "_physio.json"),
            ])

        existing = [p for p in planned if p.exists()]
        if existing:
            raise FileExistsError(
                f"Split outputs already exist for {edf_path}: {existing}"
            )

        created = []

        try:
            with pyedflib.EdfReader(str(edf_path)) as reader:
                if reader.signals_in_file != len(channels):
                    raise ValueError(
                        f"EDF/TSV channel count mismatch: {edf_path}"
                    )

                labels = reader.getSignalLabels()
                if labels != channels["name"].astype(str).tolist():
                    raise ValueError(
                        f"EDF/TSV channel order mismatch: {edf_path}"
                    )

                headers = reader.getSignalHeaders()
                file_header = reader.getHeader()

                for muscle, group in muscle_groups.items():
                    prefix = group["prefix"]
                    indices = group["indices"]

                    out_edf = edf_path.with_name(prefix + "_emg.edf")
                    out_tsv = edf_path.with_name(prefix + "_channels.tsv")
                    out_json = edf_path.with_name(prefix + "_emg.json")

                    signals = [
                        reader.readSignal(i, digital=True)
                        for i in indices
                    ]
                    selected_headers = [
                        headers[i].copy() for i in indices
                    ]

                    created.append(out_edf)
                    with pyedflib.EdfWriter(
                        str(out_edf),
                        len(indices),
                        file_type=pyedflib.FILETYPE_EDFPLUS
                    ) as writer:
                        writer.setHeader(
                            cast(dict[str, Any], file_header)
                        )
                        writer.setSignalHeaders(
                            cast(list[dict[str, Any]], selected_headers)
                        )
                        writer.writeSamples(signals, digital=True)

                    selected = channels.iloc[indices].copy()

                    created.append(out_tsv)
                    selected.to_csv(
                        out_tsv, sep="\t", index=False, na_rep="n/a"
                    )

                    meta = metadata.copy()
                    meta["EMGChannelCount"] = group["n_emg"]
                    meta["TriggerChannelCount"] = len(trig_indices)
                    meta["RecordingDuration"] = reader.getFileDuration()

                    created.append(out_json)
                    with open(out_json, "w", encoding="utf-8") as f:
                        json.dump(
                            meta, f, indent=2, ensure_ascii=False
                        )

                    # Preserve original channel metadata definitions.
                    if channels_json_path.is_file():
                        out_channels_json = edf_path.with_name(
                            prefix + "_channels.json"
                        )
                        created.append(out_channels_json)
                        shutil.copy2(
                            channels_json_path, out_channels_json
                        )

                    print(
                        f"  {muscle}: {group['n_emg']} EMG"
                        + (
                            f" + {len(trig_indices)} TRIG"
                            if trig_indices else ""
                        )
                    )

                if force_indices:
                    prefix = make_prefix("force")
                    out_tsv = edf_path.with_name(
                        prefix + "_physio.tsv.gz"
                    )
                    out_json = edf_path.with_name(
                        prefix + "_physio.json"
                    )

                    rates = [
                        reader.getSampleFrequency(i)
                        for i in force_indices
                    ]
                    if not np.allclose(rates, rates[0]):
                        raise ValueError(
                            f"Different force sampling rates: {edf_path}"
                        )

                    force_columns = []
                    force_metadata = {}

                    for i in force_indices:
                        side = sides.iloc[i].lower()
                        column = f"force_{side}"
                        force_columns.append(column)

                        force_metadata[column] = {
                            "Description": (
                                f"Force signal from the {side} sensor "
                                f"({labels[i]})."
                            ),
                            "Units": str(channels.iloc[i]["units"]),
                        }

                    data = np.column_stack([
                        reader.readSignal(i)
                        for i in force_indices
                    ])

                    created.append(out_tsv)
                    with gzip.open(
                        out_tsv, "wt", encoding="utf-8"
                    ) as f:
                        np.savetxt(
                            f, data, delimiter="\t", fmt="%.10g"
                        )

                    physio_meta = {
                        "SamplingFrequency": float(rates[0]),
                        "StartTime": 0,
                        "Columns": force_columns,
                        **force_metadata,
                    }

                    for key in (
                        "PowerLineFrequency",
                        "Manufacturer",
                        "ManufacturersModelName",
                        "SoftwareVersions",
                        "OpenEphysExperiment",
                        "OpenEphysRecording",
                    ):
                        if key in metadata:
                            physio_meta[key] = metadata[key]

                    created.append(out_json)
                    with open(out_json, "w", encoding="utf-8") as f:
                        json.dump(
                            physio_meta, f,
                            indent=2, ensure_ascii=False
                        )

                    print(
                        f"  FORCE: {len(force_indices)} channels "
                        f"({', '.join(force_columns)})"
                    )

            # Check that all replacement files exist and are nonempty.
            if not all(
                p.is_file() and p.stat().st_size > 0
                for p in planned
            ):
                raise IOError(
                    f"One or more output files are missing or empty: {edf_path}"
                )

            # Remove original combined EDF and all associated sidecars.
            original_files = [
                edf_path,
                channels_path,
                channels_json_path,
                json_path,
            ]

            for path in original_files:
                path.unlink(missing_ok=True)

            processed += 1
            print(
                f"Processed: {edf_path.relative_to(path_bids)}"
            )

        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise

    print(
        f"\nFinished: {processed} recordings split by muscle."
    )
