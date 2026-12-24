"""Unpack the saved satellite panels: code/gee/*.csv.gz to code/gee/*.csv. Panels that are already there stay as they are."""
import gzip
from pathlib import Path

for packed in sorted((Path(__file__).resolve().parents[1] / "gee").glob("*.csv.gz")):
    panel = packed.with_suffix("")
    if panel.exists():
        print("already there", panel.name)
    else:
        panel.write_bytes(gzip.decompress(packed.read_bytes()))
        print("unpacked", panel.name)
