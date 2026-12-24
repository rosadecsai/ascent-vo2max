"""Optional step 0: memory-mappable copies of the FitRec extract.

tools/filtrar_fitrec.py writes the extract as fitrec_runs_NNN.npz files.  With many worker processes
each of them would load the arrays in full; this script writes each array as runs_NNN_<array>.npy,
which s1_windows.py and s4_controls.py then open memory-mapped.  The values are unchanged.

    FITREC_DIR=/path/to/extract python s0_convert.py
"""
import glob
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FITREC = os.environ.get("FITREC_DIR", os.path.join(ROOT, "data", "fitrec"))

if __name__ == "__main__":
    for path in sorted(glob.glob(os.path.join(FITREC, "fitrec_runs_*.npz"))):
        k = int(os.path.basename(path)[len("fitrec_runs_"):-len(".npz")])
        z = np.load(path)
        for a in ("hr", "alt", "dist", "t"):
            np.save(os.path.join(FITREC, f"runs_{k:03d}_{a}.npy"), z[a])
        print("converted", os.path.basename(path))
