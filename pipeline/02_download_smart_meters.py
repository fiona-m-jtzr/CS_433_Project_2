"""
Dataset: Kaiser et al., "Dataset on residential electricity load profiles in Switzerland"
         https://doi.org/10.5281/zenodo.21398769  (CC BY 4.0)

"""
import random
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

import pandas as pd
from remotezip import RemoteZip

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  
from config import METER_DIR, SEED

URL = "https://zenodo.org/records/21398769/files/dataset.zip?download=1"
OUT = METER_DIR
OUT.mkdir(parents=True, exist_ok=True)    # also creates data/raw/
N_METERS = 1000
INSTALLATION_TYPES = ["Apartment", "Single-family house"]
EXCLUDE_INJECTING = True
INJECTION_TOL_KWH = 0.0   # e.g. 1.0 to tolerate tiny metering artefacts


def read_csv(z, name, **kw):
    """Read a semicolon-separated CSV straight out of the remote zip."""
    with z.open(name) as f:
        df = pd.read_csv(f, sep=";", **kw)
    # Normalise headers: "0_meter_id" / "kWh to grid" -> "meter_id" / "kwh_to_grid"
    df.columns = (
        df.columns.str.strip()
        .str.replace(r"^\d_", "", regex=True)
        .str.replace(" ", "_")
        .str.lower()
    )
    return df


with RemoteZip(URL) as z:
    names = z.namelist()

    meter_files = {
        PurePosixPath(n).stem: n
        for n in names
        if n.endswith(".csv") and "smart_meter_data" in PurePosixPath(n).parent.as_posix()
    }
    meta_name = next(n for n in names if n.endswith("metadata.csv"))
    print(f"{len(meter_files)} smart meter files in zip")

    # --- metadata: installation type, connected loads, pilot tariff ---
    meta = read_csv(z, meta_name)
    meta["meter_id"] = meta["meter_id"].astype(str)
    meta.to_csv(OUT / "metadata.csv", index=False)

    for itype, count in Counter(meta["installation_type"]).most_common():
        print(f"  {count:5d}  {itype}")

    candidates = meta
    if INSTALLATION_TYPES:
        candidates = candidates[candidates["installation_type"].isin(INSTALLATION_TYPES)]
    if EXCLUDE_INJECTING and "max_net_injection" in candidates:
        # Cheap pre-filter from the metadata (no download needed): meters with a
        # positive maximum net injection in 2023/24 are known to feed in.
        inj = pd.to_numeric(candidates["max_net_injection"], errors="coerce")
        n_before = len(candidates)
        candidates = candidates[~(inj > 0)]
        print(f"Metadata pre-filter: skipped {n_before - len(candidates)} meters with "
              f"max_net_injection > 0")
    ids = sorted(set(candidates["meter_id"]) & set(meter_files))

    # Go through the candidates in a reproducible random order until N_METERS
    # meters have passed the check (the metadata only covers 2023/24 after the
    # PV installation year was removed, so every file is checked as well).
    order = random.Random(SEED).sample(ids, len(ids))
    kept = skipped = 0
    for mid in order:
        if kept >= N_METERS:
            break
        target = OUT / f"{mid}.csv"
        if target.exists():
            df = pd.read_csv(target)
        else:
            df = read_csv(z, meter_files[mid])
            df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
            df = df.set_index("timestamp_utc").sort_index()

            # 15-min energy -> mean power over the interval (x4).
            # Sign convention: positive = consumption (load convention).
            df["p_kw"] = 4 * (df["kwh_to_installation"] - df["kwh_to_grid"])
            # NB: reactive energy is only registered while active energy is withdrawn
            # (OBIS 5.8.0 = inductive, 8.8.0 = capacitive).
            df["q_kvar"] = 4 * (df["kvarh_to_installation"] - df["kvarh_to_grid"])

        injected = df["kwh_to_grid"].clip(lower=0).sum()
        if EXCLUDE_INJECTING and injected > INJECTION_TOL_KWH:
            skipped += 1
            print(f"  skip {mid}: {injected:.1f} kWh injected into the grid")
            continue  # not saved (an older copy in OUT is left as it is)

        kept += 1
        if not target.exists():
            df.to_csv(target)
        itype = meta.loc[meta["meter_id"] == mid, "installation_type"].iat[0]
        print(
            f"[{kept}/{N_METERS}] {mid} ({itype}): {len(df)} steps, "
            f"P_max={df['p_kw'].max():.1f} kW, Q_max={df['q_kvar'].max():.2f} kvar"
        )

    print(f"\nKept {kept} meters, skipped {skipped} injecting meters")
    if kept < N_METERS:
        print(f"Only {kept} suitable meters found (wanted {N_METERS})")
    