#!/usr/bin/env python3
"""List the first disk-resident file of every NanoAODv15 dataset, as local test inputs.

Reads SMQawa dataset lists (one /PRIMARY/PROCESSED/TIER per line, '#' starts a
comment), finds the matching NanoAODv15 datasets in DAS and writes, for each one,
the first file in LFN order that has a replica on disk. The output feeds grid-xrd:

    pixi run get --mirror /Volumes/Elements/CMS/SMQawaTestFiles first-files.txt

which writes /store/X.root to /Volumes/Elements/CMS/SMQawaTestFiles/store/X.root.

By default each listed dataset is used as written. To find the same samples in other
campaigns or years (e.g. 2022/2023 from the 2024 lists):
  --mc-campaign C   look up every NANOAODSIM primary dataset in MC campaign C,
                    e.g. Run3Summer22NanoAODv15 (repeatable);
  --data-year Y     look up every NANOAOD primary dataset in all suberas of year Y,
                    /PRIMARY/RunY*/NANOAOD (repeatable).

Only NanoAODv15 is kept: the processed name must say so (NanoAODv15, NANOv15) or
DAS must report a CMSSW_15_0_X release. A data subera is kept only if it contains
runs of the golden JSON SMQawa analyses; this drops heavy-ion, low-pileup and other
special runs. Every dataset that is dropped is reported, with the reason.

Runs on lxplus: needs dasgoclient, a valid grid proxy and /cvmfs (or QAWA_CVMFS_HEAD).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASET_RE = re.compile(r"^/[^/\s]+/[^/\s]+/[^/\s]+$")
DATA_ERA_RE = re.compile(r"^Run(\d{4})[A-Z]")
V15_NAME_RE = re.compile(r"NanoAODv15|NANOv15")
V15_RELEASE_PREFIX = "CMSSW_15_0_"
TAPE_SITE_RE = re.compile(r"_(Tape|MSS|Buffer|Export)$")
DAS_ATTEMPTS = 3

SMQAWA = Path(__file__).resolve().parent.parent
# The lumi masks of wztau2lnu_inclusive.py: Run 2 from the package data, Run 3 from CVMFS.
GOLDEN_JSON = {
    "2016": SMQAWA / "src/qawa/data/json/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt",
    "2017": SMQAWA / "src/qawa/data/json/Cert_294927-306462_13TeV_UL2017_Collisions17_GoldenJSON.txt",
    "2018": SMQAWA / "src/qawa/data/json/Cert_314472-325175_13TeV_Legacy2018_Collisions18_JSON.txt",
    "2022": "DC/Collisions22/2026-05-28/Cert_Collisions2022_355100_362760_Golden.json",
    "2023": "DC/Collisions23/2026-05-28/Cert_Collisions2023_366442_370790_Golden.json",
    "2024": "DC/Collisions24/2026-08-04/Cert_Collisions2024_378981_386951_Golden.json",
    "2025": "DC/Collisions25/2026-07-30/Cert_Collisions2025_391658_398903_Golden.json",
}


def das(query):
    """Run a dasgoclient query and return its non-empty output lines."""
    for attempt in range(1, DAS_ATTEMPTS + 1):
        result = subprocess.run(["dasgoclient", f"-query={query}"], capture_output=True, text=True, timeout=600)
        if result.returncode == 0:
            return [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if attempt < DAS_ATTEMPTS:
            time.sleep(10 * attempt)
    raise RuntimeError(f"dasgoclient failed for '{query}': {result.stderr.strip()}")


def read_datasets(paths):
    datasets = []
    for path in paths:
        for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if DATASET_RE.match(line):
                datasets.append(line)
            else:
                print(f"{path}:{number}: not a /PRIMARY/PROCESSED/TIER dataset, ignored: {line}", file=sys.stderr)
    return list(dict.fromkeys(datasets))


def lookup_patterns(datasets, mc_campaigns, data_years):
    """The DAS dataset names or wildcard patterns to resolve, in input order."""
    patterns = []
    for dataset in datasets:
        primary, _, tier = dataset.strip("/").split("/")
        if tier == "NANOAODSIM" and mc_campaigns:
            patterns += [f"/{primary}/{campaign}-*/{tier}" for campaign in mc_campaigns]
        elif tier == "NANOAOD" and data_years:
            patterns += [f"/{primary}/Run{year}*/{tier}" for year in data_years]
        else:
            patterns.append(dataset)
    return list(dict.fromkeys(patterns))


def load_golden_runs(cvmfs_head, overrides):
    paths = dict(GOLDEN_JSON)
    paths.update(overrides)
    runs = {}
    for year, path in paths.items():
        path = Path(path)
        if not path.is_absolute():
            path = cvmfs_head / "cms-griddata.cern.ch/cat/metadata" / path
        if path.exists():
            runs[year] = {int(run) for run in json.loads(path.read_text())}
        else:
            print(f"golden JSON for {year} not found, its data will be dropped: {path}", file=sys.stderr)
    return runs


def is_v15(dataset):
    if V15_NAME_RE.search(dataset.split("/")[2]):
        return True
    return any(release.startswith(V15_RELEASE_PREFIX) for release in das(f"release dataset={dataset}"))


def drop_reason(dataset, golden_runs):
    """Why a dataset is not used, or None if it is."""
    if not is_v15(dataset):
        return f"not NanoAODv15 (no v15 in the name, no {V15_RELEASE_PREFIX}X release)"
    if dataset.endswith("/NANOAOD"):
        era = DATA_ERA_RE.match(dataset.split("/")[2])
        if era is None:
            return "data dataset without a RunYYYYX era"
        year = era.group(1)
        if year not in golden_runs:
            return f"no golden JSON for {year}"
        if not golden_runs[year] & {int(run) for run in das(f"run dataset={dataset}")}:
            return "no golden-JSON runs (heavy-ion, low-pileup or other special run)"
    return None


def first_disk_file(dataset, max_files):
    files = sorted(das(f"file dataset={dataset}"))
    for lfn in files[:max_files]:
        if any(not TAPE_SITE_RE.search(site) for site in das(f"site file={lfn}")):
            return lfn, None
    if not files:
        return None, "no files"
    return None, f"none of the first {min(len(files), max_files)} files has a disk replica"


def process(dataset, golden_runs, max_files):
    reason = drop_reason(dataset, golden_runs)
    if reason:
        return None, reason
    return first_disk_file(dataset, max_files)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lists", nargs="+", help="SMQawa dataset lists")
    parser.add_argument("-o", "--output", required=True, help="file list for `pixi run get --mirror`")
    parser.add_argument("--datasets-out", help="also write the datasets used, in the SMQawa list format")
    parser.add_argument("--mc-campaign", action="append", default=[], help="MC campaign to look up instead, e.g. Run3Summer22NanoAODv15")
    parser.add_argument("--data-year", action="append", default=[], help="data year whose suberas to look up instead, e.g. 2022")
    parser.add_argument("--golden", action="append", default=[], metavar="YEAR=PATH", help="golden JSON to use for YEAR")
    parser.add_argument("--max-files", type=int, default=20, help="files to try per dataset before giving up (default 20)")
    parser.add_argument("--jobs", type=int, default=4, help="concurrent datasets (default 4)")
    args = parser.parse_args()

    cvmfs_head = Path(os.environ.get("QAWA_CVMFS_HEAD", "/cvmfs"))
    golden_runs = load_golden_runs(cvmfs_head, dict(item.split("=", 1) for item in args.golden))

    patterns = lookup_patterns(read_datasets(args.lists), args.mc_campaign, args.data_year)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        matches = list(pool.map(lambda pattern: das(f"dataset dataset={pattern}"), patterns))
    not_found = [pattern for pattern, found in zip(patterns, matches) if not found]
    datasets = list(dict.fromkeys(dataset for found in matches for dataset in sorted(found)))

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(lambda dataset: process(dataset, golden_runs, args.max_files), datasets))

    used = [(dataset, lfn) for dataset, (lfn, _) in zip(datasets, results) if lfn]
    dropped = [(dataset, reason) for dataset, (lfn, reason) in zip(datasets, results) if not lfn]
    with open(args.output, "w") as stream:
        stream.write(f"# {' '.join(sys.argv)}\n")
        for dataset, lfn in used:
            stream.write(f"# {dataset}\n{lfn}\n")
    if args.datasets_out:
        Path(args.datasets_out).write_text("".join(f"{dataset}\n" for dataset, _ in used))

    print(f"{len(used)} files written to {args.output}", file=sys.stderr)
    if dropped:
        print(f"\n{len(dropped)} datasets dropped:", file=sys.stderr)
        for dataset, reason in dropped:
            print(f"  {dataset}: {reason}", file=sys.stderr)
    if not_found:
        print(f"\n{len(not_found)} lookups found no dataset in DAS:", file=sys.stderr)
        for pattern in not_found:
            print(f"  {pattern}", file=sys.stderr)


if __name__ == "__main__":
    main()
