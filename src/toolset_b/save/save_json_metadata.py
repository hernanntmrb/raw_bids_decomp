from pathlib import Path
from bids_tools.ds import DatasetJSON, SideJSON

def save_json_metadata(obj: DatasetJSON | SideJSON, json_path: Path | str, exclude_prefix: str | tuple | None = None):
    import json
    from dataclasses import asdict, fields, MISSING

    data = asdict(obj)

    for field in fields(obj):
        if exclude_prefix and field.name.startswith(exclude_prefix):
            del data[field.name]  # omit if prefix marked for exclusion
        elif data[field.name] is None:
            if field.default is None:
                del data[field.name]  # omit if optional and empty
            elif field.default is MISSING:
                data[field.name] = "n/a"  # following BIDS for empty
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, sort_keys=True)

    return
