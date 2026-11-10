"""
Extract a random sample of smart meters from the full CKW open data set A
(one gzip-compressed CSV per month, columns: id, timestamp, value_kwh).

The monthly files are 1-5 GB compressed, so they are never loaded at once:
each file is streamed (download -> gunzip -> CSV) in chunks, only the rows of
the chosen meters are kept, and the rest is thrown away immediately.

Steps
  1. pick_ids()       : read the meter IDs of one month and draw N_METERS at random
  2. extract_month()  : for every month, keep only the rows of those meters
  3. write_per_meter(): one parquet file per meter (same layout as batch_0424),
                        dropping meters with too little data

Every step saves its result, so the script can be stopped (Control+C) and
restarted: finished months are skipped.
"""
import gzip
import random
import time
from pathlib import Path

import pandas as pd

# ------------------------------------------------------------------ settings
# Copy the link of one monthly file from https://open.data.axpo.com/%24web/index.html#dataset-a
# and replace the month (e.g. 202301) with {month}. Alternatively, download the
# .csv.gz files yourself and set SOURCE to that local folder, e.g. "ckw_downloads/...{month}.csv.gz".
SOURCE = "https://axsa4prod4publicdata4sa.blob.core.windows.net/$web/ckw_opendata_smartmeter_dataset_a_{month}.csv.gz"
MONTHS = [f"2022{m:02d}" for m in range(1, 13)]   # e.g. all of 2022; available: 202101-202402
ID_MONTH = MONTHS[0]        # month whose meters are sampled
ID_SCAN_CHUNKS = None       # None = scan the whole month for IDs; e.g. 5 = only the first chunks (faster)
N_METERS = 500
SEED = 42
MIN_COVERAGE = 0.95         # keep meters with at least 95 % of all time steps
CHUNK_ROWS = 2_000_000      # rows per chunk; lower it if memory is tight

HERE = Path(__file__).parent
IDS_FILE = HERE / "ckw_sample_ids.txt"
RAW_DIR = HERE / "ckw_raw"          # one filtered parquet per month
OUT_DIR = HERE / "ckw_meters"       # one parquet per meter (input for assign_meters.py)


# ------------------------------------------------------------------ streaming
def stream_csv(month, usecols=None):
    """Yield DataFrame chunks of one monthly file without holding it in memory."""
    src = SOURCE.format(month=month)
    dtypes = {"id": "string", "timestamp": "string", "value_kwh": "float32"}
    if usecols:
        dtypes = {k: v for k, v in dtypes.items() if k in usecols}
    kwargs = dict(usecols=usecols, dtype=dtypes, chunksize=CHUNK_ROWS)

    if src.startswith("http"):
        import requests
        with requests.get(src, stream=True, timeout=60) as r:
            r.raise_for_status()
            with gzip.GzipFile(fileobj=r.raw) as gz:
                yield from pd.read_csv(gz, **kwargs)
    else:
        yield from pd.read_csv(src, compression="gzip", **kwargs)


# ------------------------------------------------------------------ step 1
def pick_ids():
    if IDS_FILE.exists():
        ids = IDS_FILE.read_text().split()
        print(f"Using {len(ids)} meter IDs from {IDS_FILE.name}")
        return set(ids)

    print(f"Collecting meter IDs from {ID_MONTH} ...")
    all_ids = set()
    for i, chunk in enumerate(stream_csv(ID_MONTH, usecols=["id"])):
        all_ids.update(chunk["id"].dropna().unique())
        print(f"  chunk {i + 1}: {len(all_ids):,} distinct meters so far", end="\r")
        if ID_SCAN_CHUNKS and i + 1 >= ID_SCAN_CHUNKS:
            break
    print()
    n = min(N_METERS, len(all_ids))
    chosen = sorted(random.Random(SEED).sample(sorted(all_ids), n))
    IDS_FILE.write_text("\n".join(chosen))
    print(f"Drew {n} of {len(all_ids):,} meters -> {IDS_FILE.name}")
    return set(chosen)


# ------------------------------------------------------------------ step 2
def extract_month(month, ids):
    out = RAW_DIR / f"{month}.parquet"
    if out.exists():
        print(f"{month}: already done, skipping")
        return
    t0, rows, parts = time.time(), 0, []
    for chunk in stream_csv(month):
        rows += len(chunk)
        sel = chunk[chunk["id"].isin(ids)]
        if len(sel):
            parts.append(sel)
        print(f"  {month}: {rows:,} rows read, {sum(map(len, parts)):,} kept "
              f"({time.time() - t0:.0f} s)", end="\r")
    print()
    if not parts:
        print(f"{month}: none of the chosen meters found")
        return
    df = pd.concat(parts, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    RAW_DIR.mkdir(exist_ok=True)
    df.to_parquet(out, index=False)


# ------------------------------------------------------------------ step 3
def write_per_meter():
    files = sorted(RAW_DIR.glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(["id", "timestamp"])

    n_steps = df["timestamp"].nunique()
    coverage = df.groupby("id").size() / n_steps
    keep = coverage[coverage >= MIN_COVERAGE].index
    print(f"{len(keep)} of {len(coverage)} meters have >= {MIN_COVERAGE:.0%} of "
          f"{n_steps:,} time steps")

    OUT_DIR.mkdir(exist_ok=True)
    for meter_id, g in df[df["id"].isin(keep)].groupby("id"):
        (g[["timestamp", "value_kwh"]]
         .sort_values("timestamp")
         .to_parquet(OUT_DIR / f"{meter_id}.parquet", index=False))
    print(f"Wrote {len(keep)} meter files to {OUT_DIR}")


if __name__ == "__main__":
    ids = pick_ids()
    for m in MONTHS:
        extract_month(m, ids)
    write_per_meter()