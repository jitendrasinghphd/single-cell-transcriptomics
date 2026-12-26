"""Build a sparse count matrix from the four human files in GEO GSE84133."""
import gzip
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE84nnn/GSE84133/suppl/GSE84133_RAW.tar"
CHECK = "aed2d208d47a36658aa0e63629afe5d4144ef465a8e3d9a0f377422b1f1073dc"


def prepare(archive):
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != CHECK:
        raise ValueError("Verify archive version against GEO")
    rows, matrices, genes = [], [], None
    with tarfile.open(archive) as tar:
        for donor in range(1, 5):
            name = f"GSM{2230756+donor}_human{donor}_umifm_counts.csv.gz"
            with gzip.open(tar.extractfile(name), "rt") as fh:
                header = fh.readline().strip().split(",")[3:]
                if genes is not None and header != genes:
                    raise ValueError("Gene order differs")
                genes = header
                for line in fh:
                    cell, _, label, values = line.split(",", 3)
                    counts = np.fromstring(values, sep=",", dtype=np.int32)
                    if counts.size != len(genes) or counts.min() < 0 or not counts.any():
                        raise ValueError(cell)
                    rows.append((cell, donor, label))
                    matrices.append(sparse.csr_matrix(counts.reshape(1, -1)))
    meta = pd.DataFrame(rows, columns=["cell", "donor", "label"])
    print(pd.crosstab(meta.label, meta.donor))
    meta.to_csv("cells.csv", index=False)
    sparse.save_npz("counts.npz", sparse.vstack(matrices))
    Path("genes.txt").write_text("\n".join(genes)+"\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1] if len(sys.argv)>1 else "GSE84133_RAW.tar"))
