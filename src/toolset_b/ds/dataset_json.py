from pathlib import Path
from dataclasses import dataclass

@dataclass
class DatasetJSON:
    Name: str
    Keywords: list[str]
    DatasetType: str
    CitationAuthors: list[dict[str, str]]
    CitationDate: str
    EthicsApprovals: list[str]
    Funding: list[str] | None = None
    CitationHowToAcknowledge: str | None = ("Please acknowledge this dataset by citing "
                                    "its authors, name, version and DOI (if available), "
                                    "as well as any associated publication(s) listed in references.")
    DatasetDOI: str | None = None
    DatasetVersion: str | None = None

    BIDSVersion: str = "1.11.2"

    CitationReferencesAndLinks: list[str] | None = None
    CitationLicense: str = "CC-BY-4.0"

    ReadmeOverview: str | None = None
    ReadmeModalities: list[str] | None = None
    ReadmeReferences: str | None = None
    ReadmeStructureNotes: str = ""

    def validate(self):
        """Validate values in dataset description file."""

        # DatasetType:
        opts = {"raw", "derivative", "study"}
        is_valid = all(item in opts for item in self.DatasetType)
        assert is_valid, f"Units must be one of the following: {opts}"

    def build_citation(self) -> str:
        import json
        quote = lambda value: json.dumps(value, ensure_ascii=False)
        message = self.CitationHowToAcknowledge or "Please cite this dataset and its associated publications."
        lines = [
            "cff-version: 1.2.0",
            f"message: {quote(message)}",
            "type: dataset",
            "authors:",
        ]
        for author in self.CitationAuthors:
            lines.extend([
                f"  - family-names: {quote(author['family-names'])}",
                f"    given-names: {quote(author['given-names'])}",
            ])
            if author.get("orcid"):
                orcid = author["orcid"]
                if not orcid.startswith(("https://", "http://")):
                    orcid = f"https://orcid.org/{orcid}"
                lines.append(f"    orcid: {orcid}")
        lines.append(f"title: {quote(self.Name)}")
        if self.DatasetVersion:
            lines.append(f"version: {quote(self.DatasetVersion)}")
        if self.DatasetDOI:
            doi = self.DatasetDOI.removeprefix("https://doi.org/")
            lines.extend([
                "identifiers:",
                "  - type: doi",
                f"    value: {quote(doi)}",
            ])
        lines.append(f"date-released: {self.CitationDate}")
        if self.CitationLicense:
            lines.append(f"license: {self.CitationLicense}")
        if self.CitationReferencesAndLinks:
            lines.append("references:")
            for ref in self.CitationReferencesAndLinks:
                if ref.startswith("https://doi.org/"):
                    lines.extend([
                        "  - type: generic",
                        f"    title: {quote(ref)}",
                        f"    doi: {quote(ref.removeprefix('https://doi.org/'))}",
                    ])
                else:
                    lines.extend([
                        "  - type: generic",
                        f"    title: {quote(ref)}",
                    ])
                    if ref.startswith(("https://", "http://")):
                        lines.append(f"    url: {quote(ref)}")
        return "\n".join(lines) + "\n"

    def build_license(self) -> str:
        from datetime import date

        if self.CitationLicense != "CC-BY-4.0":
            raise ValueError(f"Unsupported license: {self.CitationLicense}")

        authors = ", ".join(
            f"{author['given-names']} {author['family-names']}"
            for author in self.CitationAuthors
        )
        license_text = (
            f"{self.Name} © {date.fromisoformat(self.CitationDate).year} by {authors} is licensed under CC BY 4.0.\n"
            "https://creativecommons.org/licenses/by/4.0/\n"
        )
        return license_text

    def build_readme(self, folder=None) -> str:
        from ..readme import build_readme
        return build_readme(self, folder)

    def update_readme(self, folder, structure_notes=None):
        from ..readme import update_readme
        return update_readme(self, folder, structure_notes)

    def save(self, folder: Path, prefix_for_exclusion_in_json: str | tuple | None = ("Readme", "Citation")):
        from bids_tools.save import save_json_metadata

        save_json_metadata(self, folder / "dataset_description.json", exclude_prefix=prefix_for_exclusion_in_json)

        (folder / "README.md").write_text(
            self.build_readme(),
            encoding="utf-8"
        )

        (folder / "LICENSE").write_text(
            self.build_license(),
            encoding="utf-8"
        )

        (folder / "CITATION.cff").write_text(
            self.build_citation(),
            encoding="utf-8"
        )