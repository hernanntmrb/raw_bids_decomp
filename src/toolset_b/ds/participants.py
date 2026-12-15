from pathlib import Path
from dataclasses import dataclass, field
from typing import ClassVar
from copy import deepcopy

@dataclass
class Participants:
    participant_id: list[str]
    species: list[str]
    age: list[int]
    sex: list[str]
    strain: list[str] | None = None
    weight: list[int] | None = None

    _DEFAULT_METADATA: ClassVar[dict[str, dict]] = {
        "participant_id": {"Description": "Unique participant identifier"},
        "species": {"Description": "Species of the participant"},
        "strain": {"Description": "Strain of the participant"},
        "age": {"Description": "Age of the participant", "Units": "years"},
        "weight": {"Description": "Weight of the participant", "Units": "kg"},
        "sex": {
            "Description": "Biological sex of the participant",
            "Levels": {"M": "Male", "F": "Female"}
        }
    }
    metadata_participant: dict = field(
        default_factory=lambda: deepcopy(Participants._DEFAULT_METADATA)
    )

    def save_metadata(self, output_path: Path | str):
        import json

        info = {
            key: value
            for key, value in self.metadata_participant.items()
            if getattr(self, key, None) is not None
        }

        with open(Path(output_path) / "participants.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=4, ensure_ascii=False)

    def save(self, output_path: Path, selected: list[int | str]):
        import pandas as pd

        selected_ids = [
            f"sub-{int(str(i).removeprefix('sub-')):02d}"
            for i in selected
        ]
        indices = [self.participant_id.index(pid) for pid in selected_ids]
        df = pd.DataFrame({
            key: [values[i] for i in indices]
            for key, values in vars(self).items()
            if not key.startswith("_")
               and key != "metadata_participant"
               and values is not None
        })
        df.to_csv(output_path / "participants.tsv", sep="\t", index=False)
        self.save_metadata(output_path)
