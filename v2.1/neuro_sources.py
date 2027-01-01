"""Fetch pinned public brain data for non-commercial research. See NEURO.md."""
from hashlib import sha256
from pathlib import Path
import os
import shutil
import tempfile
import urllib.request

BASE = Path(__file__).resolve().parent / "neuro_data"
MODEL = "https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/"
LABELS = "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/8587524c1748ce5ef2080822a2fc890fc03bf597/supplemental_files/"
FILES = {
    "Connectivity_783.parquet": (MODEL, "efeb23fb99098e9c390f6869969b2a121a2ee92c833cfc45ecb2c1d8e1af0347"),
    "Completeness_783.csv": (MODEL, "bbb847a4cc2caaa7a16349722d220c087317b946d148d4d592d94d250617a311"),
    "Supplemental_file1_neuron_annotations.tsv": (LABELS, "9a4f8b2f843196074431ebd7cd883536afa1be86c8a4ce90970441e8be81d1be"),
}


def verify(folder=BASE, download=False):
    folder = Path(folder)
    for name, (base, digest) in FILES.items():
        target = folder/name
        if not target.exists():
            if not download:
                raise FileNotFoundError(f"Missing {name}. Run neuro_sources.py first.")
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                part = Path(tmp)/name
                print("Downloading", name, flush=True)
                with urllib.request.urlopen(base + name, timeout=90) as source, part.open("wb") as dst:
                    shutil.copyfileobj(source, dst)
                if sha256(part.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Download failed integrity check for {name}")
                os.replace(part, target)
        if sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data version or incomplete download: {target}")


if __name__ == "__main__":
    verify(download=True)
    print("FlyWire v783 input files verified.")
