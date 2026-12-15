"""Prepare the eight GEOS-FP states ending at a GenDust initialisation."""

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from fcntl import flock, LOCK_EX
import time

import netCDF4 as nc
import numpy as np
import requests
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
FIELDS = json.loads((ROOT / "fields.json").read_text())
NAMES = list(FIELDS)
LAT = np.arange(-90, 90.1, 0.25, dtype=np.float32)
LON = np.arange(-180, 180, 0.3125, dtype=np.float32)
NASA = "https://portal.nccs.nasa.gov/datashare/gmao/geos-fp/das"
COLLECTIONS = {
    "tavg3_2d_aer_Nx": NAMES[:10],
    "tavg3_2d_adg_Nx": NAMES[10:13],
    "tavg1_2d_flx_Nx": NAMES[13:21],
    "tavg3_3d_asm_Nv": NAMES[21:42],
    "tavg1_2d_lnd_Nx": NAMES[42:],
}


def utc(value):
    result = datetime.strptime(value, "%Y-%m-%d %H:%M")
    if result.minute != 30 or result.hour % 3 != 1:
        raise argparse.ArgumentTypeError("Use 01:30, 04:30, ..., 22:30 UTC.")
    return result


def input_args(parser):
    parser.add_argument("--init", type=utc, required=True, metavar="'YYYY-MM-DD HH:MM'")
    parser.add_argument("--cache", type=Path, default=Path("cache"))


def fetch(url, dest):
    part = dest.with_name(dest.name + ".part")
    for attempt in range(4):
        try:
            start = part.stat().st_size if part.exists() else 0
            headers = {"Accept-Encoding": "identity"}
            if start:
                headers["Range"] = f"bytes={start}-"
            with requests.get(
                url, headers=headers, stream=True, timeout=(20, 180)
            ) as response:
                if response.status_code == 416 and start:
                    part.unlink()
                if response.status_code == 206:
                    if not response.headers.get("Content-Range", "").startswith(
                        f"bytes {start}-"
                    ):
                        raise IOError("Unexpected byte range")
                else:
                    start = 0
                response.raise_for_status()
                size = int(response.headers.get("Content-Length", 0))
                with part.open("ab" if start else "wb") as f, tqdm(
                    total=start + size if size else None,
                    initial=start,
                    unit="B",
                    unit_scale=True,
                    desc=dest.name,
                    leave=False,
                ) as bar:
                    for block in response.iter_content(256 * 1024):
                        bar.update(f.write(block))
                if size and part.stat().st_size != start + size:
                    raise IOError("Incomplete download")
            part.replace(dest)
            return
        except (requests.RequestException, IOError) as err:
            if (
                attempt == 3
                or getattr(getattr(err, "response", None), "status_code", None) == 404
            ):
                raise RuntimeError(f"Cannot download {url}: {err}") from err
            time.sleep(2**attempt)


def read_collection(path, stamp, group):
    def array(var, index=0):
        return np.ma.filled(ds[var][index], np.nan).astype(np.float32, copy=False)

    result = {}
    with nc.Dataset(path) as ds:
        t = ds["time"]
        actual = nc.num2date(t[0], t.units).strftime("%Y%m%d%H%M")
        if actual != stamp.strftime("%Y%m%d%H%M"):
            raise ValueError(f"Unexpected valid time {actual} in {path}")
        if not (
            np.array_equal(ds["lat"][:], LAT) and np.array_equal(ds["lon"][:], LON)
        ):
            raise ValueError(f"Unexpected GEOS grid in {path}")
        for name in COLLECTIONS[group]:
            if group == "tavg3_2d_adg_Nx":
                x = sum(array(f"{name}{i:03d}") for i in range(1, 6))
            elif "_" in name:
                var, level = name.split("_")
                x = array(var, (0, list(ds["lev"][:]).index(int(level))))
            else:
                x = array(name)
            stats = FIELDS[name]
            z = (x - stats["mean"]) / stats["std"]
            result[name] = torch.from_numpy(z).bfloat16()
    return result


def prepare(init, cache):
    cache.mkdir(parents=True, exist_ok=True)
    files = []
    for offset in tqdm(range(7, -1, -1), desc="GEOS-FP history", unit="state"):
        stamp = init - timedelta(hours=3 * offset)
        target = cache / f"{stamp:%Y%m%d%H%M}.pth"
        files.append(target)
        if target.is_file():
            continue
        with (cache / ".download.lock").open("a") as lock, TemporaryDirectory(
            dir=cache
        ) as tmp:
            flock(lock, LOCK_EX)
            if target.is_file():
                continue
            record = {}
            for group in COLLECTIONS:
                name = f"GEOS.fp.asm.{group}.{stamp:%Y%m%d_%H%M}.V01.nc4"
                path = cache / ("gendust-" + name)
                subset = cache / (name + ".pt")
                if not subset.exists():
                    if not path.exists():
                        fetch(f"{NASA}/{stamp:Y%Y/M%m/D%d}/{name}", path)
                    try:
                        values = read_collection(path, stamp, group)
                    finally:
                        path.unlink(missing_ok=True)
                    temp = Path(tmp) / subset.name
                    torch.save(values, temp)
                    temp.replace(subset)
                record.update(torch.load(subset, map_location="cpu", weights_only=True))
            record["mask"] = torch.isfinite(record["LAI"])
            partial = Path(tmp) / target.name
            torch.save(record, partial)
            partial.replace(target)
            for group in COLLECTIONS:
                (cache / f"GEOS.fp.asm.{group}.{stamp:%Y%m%d_%H%M}.V01.nc4.pt").unlink()
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    input_args(parser)
    args = parser.parse_args()
    torch.set_num_threads(2)
    prepare(args.init, args.cache)
