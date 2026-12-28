"""Download the ASQ files this analysis reads, at a fixed revision, into data/asq."""

from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "AgenticSearchQueryset/ASQ"
REVISION = "14554ef4cbadc42a05d3c99da6bc18abb9d7f81e"
TARGET = Path(__file__).resolve().parents[1] / "data" / "asq"

if __name__ == "__main__":
    snapshot_download(
        REPO,
        repo_type="dataset",
        revision=REVISION,
        local_dir=TARGET,
        allow_patterns=["README.md", "LICENSE*", "*/iter_queries.tsv", "*/retrieved_docs.tsv", "*/answers.tsv"],
    )
    print(f"ASQ revision {REVISION[:12]} is in data/asq")
