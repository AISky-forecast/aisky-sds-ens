# GenDust

**Global ensemble dust forecasts** · 3-hourly · up to 15 days · 0.25° × 0.3125°

[Hugging Face](https://huggingface.co/zhangxutao/GenDust) · [Baidu Netdisk / 百度网盘](https://pan.baidu.com/s/1z9OU_OYJVh5cX0rDMlg0Ig?pwd=1234) (提取码 `1234`) · [Quick start](#install) · [Output fields](fields.json)

![GenDust framework showing latent flow matching and autoregressive ensemble forecasting](assets/framework.png)

GenDust jointly forecasts dust, weather and land-surface conditions. Each member starts from eight consecutive GEOS-FP states and advances in 24-hour blocks. This inference repository is published as `aisky-sds-ens`. The model runs from exported TorchScript graphs.

## Install

Use Linux, Python 3.10–3.12 and an NVIDIA GPU with native BF16 support. We tested on NVIDIA L40 with Python 3.10 and PyTorch 2.9.1 (CUDA 12.8).

```bash
git clone https://github.com/AISky-forecast/aisky-sds-ens.git
cd aisky-sds-ens
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Model package

Choose one of the following ways to install `GenDust-v1.tar` (2.6 GiB). Both use the same installer, which verifies the archive and each extracted file against [SHA256SUMS](SHA256SUMS).

**Automatic download.** Run this command from the repository root to download the [model package](https://huggingface.co/zhangxutao/GenDust/resolve/main/GenDust-v1.tar) from Hugging Face and install it in `weights/`.

```bash
python weights.py
```

**Manual download.** Download the archive from [Baidu Netdisk / 百度网盘](https://pan.baidu.com/s/1z9OU_OYJVh5cX0rDMlg0Ig?pwd=1234) (extraction code `1234`) or [Hugging Face](https://huggingface.co/zhangxutao/GenDust/tree/main). Pass the local file path to the installer. The Baidu share link opens a web page and requires a browser.

```bash
python weights.py /path/to/GenDust-v1.tar
```

## Run a forecast

Start with one member and one day on the first visible GPU.

```bash
python forecast.py --init "2025-12-10 22:30" --days 1 --members 1 --output trial
```

The first run downloads the eight [NASA GEOS-FP](https://portal.nccs.nasa.gov/datashare/gmao/geos-fp/das/) analyses from 01:30 to 22:30 UTC for this example. The forecast starts at 01:30 UTC on 11 December. Subsequent runs reuse cached inputs. To prepare inputs separately, run `python download.py --init "2025-12-10 22:30"`.

A full 30-member forecast on four GPUs assigns 8, 8, 7 and 7 members, respectively.

```bash
python forecast.py --init "2025-12-10 22:30" --days 15 --members 30 --gpus 4
```

For specific GPUs and an explicit split, use `--gpu-ids 0,2 --members-per-gpu 16,14`. A single value such as `--members-per-gpu 5` assigns five members to each selected GPU. Member IDs determine the random seeds independently of GPU assignment.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `--init` | required | UTC time of the final input, every 3 h from 01:30 to 22:30 |
| `--days` | 15 | Forecast length in whole days, 1–15 |
| `--members` | 30 | Total members, inferred from explicit allocation if supplied |
| `--gpus` | 1 | Number of visible GPUs to use, starting at index 0 |
| `--gpu-ids` | automatic | Comma-separated CUDA indices in allocation order |
| `--members-per-gpu` | balanced | Equal count or one count per GPU. Automatic splits give extra members to the first GPUs |
| `--batch-size` | 1 | Members sampled together per GPU. Increase if memory permits |
| `--frame-batch` | 8 | Frames encoded or decoded together. Use 4, 2 or 1 to reduce memory |
| `--steps` | 30 | Heun integration steps per forecast day |
| `--seed` | 3407 | Base random seed |
| `--member-fields` | `dust` | Variables stored for each member |
| `--mean-fields` | `weather` | Variables stored as ensemble means |
| `--weights` | `weights/` | Model directory shared with `weights.py` |
| `--cache` | `cache/` | Processed GEOS-FP inputs shared with `download.py` |
| `--output` | `output/` | Parent directory for each initialisation. Use another directory to repeat a cycle |

## Output

Each 3-hour lead produces NetCDF4 files in physical units. Filenames retain the AISky-SDS-FM archive convention.

```text
trial/20251210_2230/
├── AISky-SDS-FM_20251210_2230+20251211_0130_V01.nc
└── members/
    └── AISky-SDS-FM_20251210_2230+20251211_0130_ens001_V01.nc
```

Both field options accept `dust` (13 variables), `weather` (29 meteorological and 3 land-surface variables), `all`, `none` or a comma-separated list from [fields.json](fields.json). For the original archive selection, use `--member-fields DUEXTTAU,DUSMASS --mean-fields all` to save individual dust optical depths at 550 nm and surface dust concentrations alongside all 45 ensemble means.

Allow roughly 13 GB of input traffic for a fresh cycle. The eight cached states occupy about 600 MB. The default 30-member, 15-day run produces 168 GB before compression and uses 18 GB of temporary storage. Output appears in the cycle directory once the forecast completes.
