import random, tempfile
from collections import Counter
from pathlib import Path, PurePosixPath
import pandapower as pp
from remotezip import RemoteZip

URL = "https://zenodo.org/records/15167589/files/aeonetos/Swiss-PDGs-v1.0.zip?download=1"
LV_PREFIX = "aeonetos-Swiss-PDGs-3354b4d/grids/pandapower_data/LV/"
OUT = Path(__file__).parent / "grids_json"; OUT.mkdir(exist_ok=True)
N_GRIDS = 20
SEED = 4

with RemoteZip(URL) as z, tempfile.TemporaryDirectory() as tmp:
    lv_files = [n for n in z.namelist()
                if n.startswith(LV_PREFIX) and n.endswith(".xlsx")]

    # overview: how many LV grids per subfolder
    per_folder = Counter(PurePosixPath(n).relative_to(LV_PREFIX).parts[0] for n in lv_files)
    print(f"{len(lv_files)} LV grid files in {len(per_folder)} subfolders")
    for folder, count in per_folder.most_common(10):
        print(f"  {count:5d}  {folder}")

    chosen = random.Random(SEED).sample(lv_files, N_GRIDS)
    for i, n in enumerate(chosen, 1):
        sub = PurePosixPath(n).relative_to(LV_PREFIX)
        target = OUT / ("__".join(sub.parent.parts) + "__" + sub.stem + ".json")
        if target.exists():
            continue
        net = pp.from_excel(z.extract(n, tmp))
        pp.to_json(net, str(target))
        print(f"[{i}/{N_GRIDS}] {target.name}: {len(net.bus)} buses, {len(net.load)} loads")