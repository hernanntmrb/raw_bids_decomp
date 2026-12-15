from pathlib import Path
from dataclasses import dataclass, fields, MISSING

@dataclass
class SideTSVChannels:
    name: list[str]  # label of the channel
    type: list[str]  # type of channel
    units: list[str]  # physical unit of the value represented in this channel

    target_muscle: list[str] | None = None  # e.g., flexors of the left forearm
    status: list[str] | None = None  # data quality observed on the channel
    status_description: list[str] | None = None  # description of noise type (SHOULD be provided)

    order: tuple[str] = ("name", "type", "units")

    def validate(self):
        """Validate values in sidecar file for channel metadata."""

        # name:
        # -"Values in name MUST be unique"
        is_unique = len(self.name) == len(set(self.name))
        assert is_unique, "Labels of channels (name) must be unique"

        # type:
        # -"Type MUST be in upper-case"
        self.type = [item.upper() for item in self.type]

        # -"Type MUST use the channel types listed below"
        opts = {"ECG", "EMG", "EOG", "HEOG", "LATENCY", "MISC", "REF", "SYSCLOCK", "TRIG", "VEOG"}
        is_valid = all(item in opts for item in self.type)
        assert is_valid, f"Units must be one of the following: {opts}"

        # units:
        # - Use international system of units:
        opts = {"V", "mV", "uV"}
        is_valid = all(item in opts for item in self.units)
        assert is_valid, f"Units must be one of the following: {opts}"

        # status:
        # - Good, bad, or n/a:
        if self.status:
            opts = {"good", "bad", "n/a"}
            is_valid = all(item in opts for item in self.status)
            assert is_valid, f"Units must be one of the following: {opts}"

    def save(self, tsv_path: Path | str):
        import csv

        data = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name != "order"
               and (getattr(self, f.name) is not None or f.default is MISSING)
        }
        columns = (
                [key for key in self.order if key in data]
                + [key for key in data if key not in self.order]
        )

        n_rows = len(data[columns[0]])
        with open(tsv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(columns)

            for i in range(n_rows):
                writer.writerow([
                    data[key][i]
                    if data[key] is not None and data[key][i] is not None
                    else "n/a"
                    for key in columns
                ])
