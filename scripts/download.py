"""Download official competitions on the experiment server."""
import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCES = {
    "favorita": ("store-sales-time-series-forecasting", ["train.csv", "stores.csv", "holidays_events.csv"]),
    "m5": ("m5-forecasting-accuracy", ["sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv"]),
    "rossmann": ("rossmann-store-sales", ["train.csv", "store.csv"]),
    "rohlik": ("rohlik-sales-forecasting-challenge-v2", ["sales_train.csv", "sales_test.csv", "inventory.csv", "calendar.csv"]),
}


def extract(archive, folder, files):
    with ZipFile(archive) as source:
        entries = {Path(entry.filename).name: entry for entry in source.infolist()}
        for name in files:
            with source.open(entries[name]) as inp, (folder / name).open("wb") as out:
                shutil.copyfileobj(inp, out)


def download(dataset, root):
    competition, files = SOURCES[dataset]
    root.mkdir(parents=True, exist_ok=True)
    target = root / dataset
    if all((target / name).is_file() and (target / name).stat().st_size for name in files):
        print(f"{dataset}: using existing CSV files", flush=True)
        return
    with TemporaryDirectory(dir=root, prefix=f".{dataset}-") as tmp:
        tmp = Path(tmp)
        subprocess.run(["kaggle", "competitions", "download", "-c", competition, "-p", str(tmp)], check=True)
        extract(tmp / f"{competition}.zip", tmp, files)
        target.mkdir(exist_ok=True)
        for name in files:
            (tmp / name).replace(target / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=list(SOURCES))
    parser.add_argument("--raw-dir", type=Path, default=DATA / "raw")
    args = parser.parse_args()
    for dataset in args.datasets:
        download(dataset, args.raw_dir)
