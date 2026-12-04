"""Schedule datasets with one active process per selected device."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--devices",default="cuda:0")
    parser.add_argument("--datasets",nargs="+",default=["rohlik","favorita","rossmann","m5"],
                        choices=["rohlik","favorita","rossmann","m5"])
    parser.add_argument("--output",type=Path,default=ROOT/"data/source_runs")
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--backbone",choices=("chronos","seasonal"),default="chronos")
    args,extra=parser.parse_known_args()
    devices=args.devices.split(",")
    if len(set(devices))!=len(devices) or len(set(args.datasets))!=len(args.datasets):
        parser.error("Use each device and dataset once")
    available=Queue()
    for device in devices:
        available.put(device)

    def worker(dataset):
        device=available.get()
        try:
            subprocess.run([sys.executable,ROOT/"experiments/run.py",dataset,"--device",device,
                            "--output",args.output,"--backbone",args.backbone,*(["--quick"] if args.quick else []),*extra],check=True)
        finally:
            available.put(device)
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        list(pool.map(worker,args.datasets))
    kind="quick" if args.quick else args.backbone
    subprocess.run([sys.executable,ROOT/"experiment/report.py",args.output/kind,*args.datasets],check=True)


if __name__=="__main__":
    main()
