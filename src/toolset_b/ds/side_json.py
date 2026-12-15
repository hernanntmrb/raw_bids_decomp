from pathlib import Path
from dataclasses import dataclass
from typing import Literal

@dataclass
class SideJSON:
    """Sidecar JSON with file metadata."""
    TaskName: str

    EMGPlacementScheme: Literal["Measured", "ChannelSpecific", "Other"]
    SamplingFrequency: float
    PowerLineFrequency: Literal[50, 60]
    EMGReference: str
    RecordingType: Literal["continuous", "discontinuous", "epoched"]
    HardwareFilters: dict | None
    SoftwareFilters: dict | None
    RecordingDuration: float = None

    EMGGround: str | None = None
    Gain: float | None = None
    InterelectrodeDistance: float | None = None

    Manufacturer: str | None = None
    ManufacturersModelName: str | None = None
    SoftwareVersions: str | None = None

    InstitutionName: str | None = None

    OpenEphysExperiment: int | None = None
    OpenEphysRecording: int | None = None

    def save(self, json_path: Path | str):
        from bids_tools.save import save_json_metadata
        save_json_metadata(self, json_path)
