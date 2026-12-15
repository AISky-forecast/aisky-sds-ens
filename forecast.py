"""Run a global GenDust ensemble from a GEOS-FP analysis."""

import argparse
from datetime import timedelta
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import netCDF4 as nc
import numpy as np
import torch
import torch.multiprocessing as mp
from tqdm import tqdm

from download import FIELDS, NAMES, LAT, LON, input_args, prepare
from weights import verify

GROUPS = {"dust": NAMES[:13], "weather": NAMES[13:], "all": NAMES, "none": []}


def select(text):
    if text in GROUPS:
        return GROUPS[text]
    names = text.split(",")
    if len(set(names)) != len(names) or set(names).difference(NAMES):
        raise argparse.ArgumentTypeError(
            "Specify distinct field names from fields.json"
        )
    return names


def distribute(total, count):
    base, extra = divmod(total, count)
    return [base + (i < extra) for i in range(count)]


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    input_args(p)
    p.add_argument("--days", type=int, default=15)
    p.add_argument("--members", type=int)
    p.add_argument("--gpus", type=int)
    p.add_argument("--gpu-ids", help="Comma-separated CUDA indices")
    p.add_argument("--members-per-gpu", help="Equal count or one count per GPU")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--frame-batch", type=int, choices=(1, 2, 4, 8), default=8)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--member-fields", type=select, default="dust")
    p.add_argument("--mean-fields", type=select, default="weather")
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--output", type=Path, default=Path("output"))
    a = p.parse_args()
    try:
        ids = (
            [int(x) for x in a.gpu_ids.split(",")]
            if a.gpu_ids
            else list(range(1 if a.gpus is None else a.gpus))
        )
        if (
            not ids
            or min(ids) < 0
            or len(set(ids)) != len(ids)
            or a.gpus not in (None, len(ids))
        ):
            p.error("Choose distinct GPUs matching --gpus")
        if a.members_per_gpu:
            counts = [int(x) for x in a.members_per_gpu.split(",")]
            if len(counts) == 1:
                counts *= len(ids)
            if len(counts) != len(ids) or a.members not in (None, sum(counts)):
                p.error("GPU counts must match the GPU list and total membership")
        else:
            counts = distribute(30 if a.members is None else a.members, len(ids))
    except ValueError:
        p.error("GPU IDs and counts must be integers")
    if (
        min(*counts, a.steps, a.batch_size, a.days) < 1
        or a.days > 15
        or sum(counts) > 32767
    ):
        p.error(
            "Choose 1–15 days, positive steps and batch size, and 1–32767 members with at least one per GPU"
        )
    if not 0 <= a.seed < 2**63:
        p.error("Use a non-negative signed 64-bit seed")
    if not a.member_fields and not a.mean_fields:
        p.error("Choose at least one output field")
    a.ids, a.counts, a.members = ids, counts, sum(counts)
    return a


def initial(codec, files, device, size):
    frames = []
    encoded = []
    mask = None
    for file in files:
        data = torch.load(file, map_location="cpu", weights_only=True)
        current = data["mask"].squeeze().bool()
        if mask is not None and not torch.equal(mask, current):
            raise ValueError(f"Land mask changed at {file}")
        mask = current
        frame = torch.stack([data[k].squeeze() for k in NAMES]).nan_to_num()
        frames.append(frame)
        if len(frames) == size:
            encoded.append(codec.encode(torch.stack(frames).to(device, torch.bfloat16)))
            frames.clear()
    return torch.cat(encoded)[None].float(), mask


def sample(flow, previous, indices, day, stats, a, rank):
    device = previous.device
    cond = ((previous - stats["condition_mean"]) / stats["condition_std"]).bfloat16()
    noise = []
    for member in indices:
        rng = torch.Generator(device=device).manual_seed(a.seed + 100000 * member + day)
        noise.append(torch.randn(previous.shape[1:], device=device, generator=rng))
    state = torch.stack(noise)
    times = torch.linspace(0, 1, a.steps + 1, device=device).tolist()

    def velocity(x, t):
        time = torch.full((len(indices),), t * 1000.0, device=device)
        return flow(x.bfloat16(), time, cond).float()

    title = f"GPU {a.ids[rank]} | day {day+1}/{a.days} | members {indices.start+1}–{indices.stop}"
    for i in tqdm(range(a.steps), desc=title, position=rank, leave=False):
        dt = times[i + 1] - times[i]
        v = velocity(state, times[i])
        w = velocity(state + dt * v, times[i + 1])
        state = state + 0.5 * dt * (v + w)
        torch.cuda.synchronize(device)
    return state * stats["target_std"] + stats["target_mean"]


def write(a, hours, frames, directory, members):
    names = a.member_fields if members else a.mean_fields
    if not names:
        return
    valid = a.init + timedelta(hours=hours)
    base = f"AISky-SDS-FM_{a.init:%Y%m%d_%H%M}+{valid:%Y%m%d_%H%M}"
    path = (
        directory / "members" / f"{base}_ens{a.members:03d}_V01.nc"
        if members
        else directory / f"{base}_V01.nc"
    )
    path.parent.mkdir(exist_ok=True)
    with nc.Dataset(path, "w") as ds:
        ds.setncatts(
            dict(
                model="GenDust",
                initial_time=a.init.isoformat(),
                valid_time=valid.isoformat(),
                lead_hours=hours,
                ensemble_size=a.members,
                seed=a.seed,
                heun_steps=a.steps,
                product_kind="ensemble_members" if members else "ensemble_mean",
            )
        )
        for key, values, units in [
            ("lat", LAT, "degrees_north"),
            ("lon", LON, "degrees_east"),
        ]:
            ds.createDimension(key, len(values))
            v = ds.createVariable(key, "f4", (key,))
            v.standard_name = "latitude" if key == "lat" else "longitude"
            v.units = units
            v[:] = values
        time = ds.createVariable("time", "i8")
        time.units = "hours since " + a.init.isoformat()
        time.assignValue(hours)
        dims = ("lat", "lon")
        if members:
            ds.createDimension("member", a.members)
            ds.createVariable("member", "i2", ("member",))[:] = np.arange(a.members)
            dims = ("member",) + dims
        for name in names:
            field = FIELDS[name]
            x = (
                torch.from_numpy(frames[:, NAMES.index(name)])
                .view(torch.bfloat16)
                .float()
                .numpy()
            )
            if not members and name not in a.member_fields:
                y = (x.mean(0, dtype=np.float64) * field["std"] + field["mean"]).astype(
                    "f4"
                )
            else:
                y = x * np.float32(field["std"]) + np.float32(field["mean"])
                if not members:
                    y = y.mean(0, dtype=np.float64).astype("f4")
            if not np.isfinite(y).all():
                raise FloatingPointError(f"Invalid {name} at +{hours} h")
            v = ds.createVariable(
                name,
                "f4",
                dims,
                zlib=True,
                complevel=2,
                shuffle=True,
                fletcher32=True,
                chunksizes=((1,) if members else ()) + x.shape[1:],
            )
            v.units = field["units"]
            v.long_name = field["long_name"]
            v.coordinates = "time"
            v[:] = y


# Preserve the exported BF16 operation order on repeated calls.
@torch.inference_mode()
@torch.jit.optimized_execution(False)
def worker(rank, a, files, folder, barrier):
    torch.set_num_threads(2)
    device = torch.device("cuda", a.ids[rank])
    torch.cuda.set_device(device)
    codec = torch.jit.load(str(a.weights / "codec.pt"), map_location=device)
    flow = torch.jit.load(str(a.weights / "flow.pt"), map_location=device)
    stats = {
        k: v.reshape(1, 1, -1, 1, 1)
        for k, v in torch.load(
            a.weights / "stats.pt", map_location=device, weights_only=True
        ).items()
    }
    history, mask = initial(codec, files, device, a.frame_batch)
    start = sum(a.counts[:rank])
    stop = start + a.counts[rank]
    history = history.expand(stop - start, -1, -1, -1, -1).cpu()
    frames = np.memmap(
        folder / "frame.bin",
        mode="r+",
        dtype="uint16",
        shape=(a.frame_batch, a.members, len(NAMES), len(LAT), len(LON)),
    )
    for day in range(a.days):
        predictions = []
        for i in range(start, stop, a.batch_size):
            indices = range(i, min(i + a.batch_size, stop))
            prev = history[i - start : indices.stop - start].to(device)
            predictions.append(sample(flow, prev, indices, day, stats, a, rank).cpu())
        history = torch.cat(predictions)
        del predictions
        # Store BF16 bit patterns in a shared file, one disjoint slice per member.
        for offset in range(0, 8, a.frame_batch):
            for i in tqdm(
                range(start, stop),
                desc=f"GPU {a.ids[rank]} | decode day {day+1}",
                position=rank,
                leave=False,
            ):
                latent = history[i - start, offset : offset + a.frame_batch].to(
                    device, torch.bfloat16
                )
                field = codec.decode(latent).cpu()
                for k in ("FRSNO", "LAI"):
                    field[:, NAMES.index(k)].masked_fill_(~mask, 0.0)
                frames[:, i] = field.view(torch.uint16).numpy()
            barrier.wait()
            for j in tqdm(
                range(rank, a.frame_batch, len(a.ids)),
                desc=f"GPU {a.ids[rank]} | NetCDF day {day+1}",
                position=rank,
            ):
                for members in (True, False):
                    write(
                        a, day * 24 + 3 * (offset + j + 1), frames[j], folder, members
                    )
            barrier.wait()


def main():
    a = parse()
    if max(a.ids) >= torch.cuda.device_count():
        raise SystemExit("Requested CUDA device unavailable")
    for i, count in zip(a.ids, a.counts):
        if torch.cuda.get_device_capability(i)[0] < 8:
            raise SystemExit("A CUDA GPU with native bfloat16 support is required")
        print(f"GPU {i} · {torch.cuda.get_device_name(i)} · {count} members")
    dest = a.output / f"{a.init:%Y%m%d_%H%M}"
    if dest.exists():
        raise SystemExit(f"{dest} already exists. Choose another --output.")
    print("Checking GenDust weights", flush=True)
    if not (a.weights / "stats.pt").is_file():
        raise SystemExit("Install GenDust-v1.tar with weights.py before forecasting.")
    verify(a.weights)
    torch.set_num_threads(2)
    files = prepare(a.init, a.cache)
    a.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.output) as tmp:
        folder = Path(tmp) / dest.name
        folder.mkdir()
        with (folder / "frame.bin").open("wb") as f:
            os.posix_fallocate(
                f.fileno(),
                0,
                a.members * len(NAMES) * len(LAT) * len(LON) * 2 * a.frame_batch,
            )
        barrier = mp.get_context("spawn").Barrier(len(a.ids))
        mp.spawn(worker, args=(a, files, folder, barrier), nprocs=len(a.ids))
        (folder / "frame.bin").unlink()
        folder.rename(dest)
    print(f"Saved {dest.resolve()}")


if __name__ == "__main__":
    main()
