#!/usr/bin/env python3
"""
Download and verify public datasets used in UTJ_616:
1. Open-Meteo ERA5 hourly 2 m temperature & RH (June-August 2015-2024) for Basra, Nasiriyah, Amarah
2. PhysioNet MIT-BIH Noise Stress Test Database (em, ma, bw)
3. Zenodo 10.5281/zenodo.17691766 (Wang, 2025 MXene-Ecoflex dry electrode spectra)
4. Mendeley Data 10.17632/yx5pb66hwz.1 (SimEMG database, Atanasoski et al., 2022)
"""
import os
import json
import hashlib
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, headers=None) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "UTJ616-Reproducibility/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as out:
        out.write(r.read())
    return dest


def fetch_era5():
    sites = {
        "Basra": (30.5085, 47.7804),
        "Dhi_Qar_Nasiriyah": (31.0579, 46.2573),
        "Maysan_Amarah": (31.8356, 47.1448),
    }
    era_dir = DATA_DIR / "era5"
    era_dir.mkdir(exist_ok=True)
    for name, (lat, lon) in sites.items():
        out_file = era_dir / f"{name}_2015_2024_JJA.json"
        if out_file.exists():
            print(f"[ERA5] Cached: {out_file.name}")
            continue
        all_times, all_t, all_rh = [], [], []
        for yr in range(2015, 2025):
            url = (
                f"https://archive-api.open-meteo.com/v1/archive?"
                f"latitude={lat}&longitude={lon}"
                f"&start_date={yr}-06-01&end_date={yr}-08-31"
                f"&hourly=temperature_2m,relative_humidity_2m&models=era5&timezone=UTC"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "UTJ616-Reproducibility/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                d = json.loads(r.read())
            all_times.extend(d["hourly"]["time"])
            all_t.extend(d["hourly"]["temperature_2m"])
            all_rh.extend(d["hourly"]["relative_humidity_2m"])
        with open(out_file, "w") as f:
            json.dump({"site": name, "lat": lat, "lon": lon, "time": all_times,
                       "temperature_2m": all_t, "relative_humidity_2m": all_rh}, f)
        print(f"[ERA5] Downloaded {name}: {len(all_t)} hours")


def fetch_nstdb():
    nst_dir = DATA_DIR / "nstdb"
    nst_dir.mkdir(exist_ok=True)
    for rec in ["em", "ma", "bw"]:
        for ext in ["hea", "dat"]:
            url = f"https://physionet.org/files/nstdb/1.0.0/{rec}.{ext}"
            dest = nst_dir / f"{rec}.{ext}"
            download_file(url, dest)
    print("[NSTDB] Downloaded em, ma, bw (.hea/.dat)")


def fetch_zenodo_wang():
    z_dir = DATA_DIR / "zenodo_wang"
    z_dir.mkdir(exist_ok=True)
    meta_file = z_dir / "record_17691766.json"
    if not meta_file.exists():
        download_file("https://zenodo.org/api/records/17691766", meta_file)
    meta = json.loads(meta_file.read_text())
    txt_files = [f for f in meta.get("files", []) if f["key"].lower().endswith(".txt")]
    for f in txt_files:
        dest = z_dir / f["key"]
        download_file(f["links"]["self"], dest)
    print(f"[Zenodo Wang] Downloaded {len(txt_files)} .txt impedance files")


def fetch_simemg():
    s_dir = DATA_DIR / "simemg"
    s_dir.mkdir(exist_ok=True)
    list_file = s_dir / "files_list.json"
    if not list_file.exists():
        download_file(
            "https://data.mendeley.com/public-api/datasets/yx5pb66hwz/files?folder_id=root&version=1",
            list_file,
            headers={"User-Agent": "Mozilla/5.0"},
        )
    files = json.loads(list_file.read_text())
    mat_files = [f for f in files if f["filename"].endswith(".mat")]
    for i, f in enumerate(mat_files):
        dest = s_dir / f["filename"]
        url = f["content_details"]["download_url"]
        download_file(url, dest, headers={"User-Agent": "Mozilla/5.0"})
    print(f"[SimEMG] Downloaded {len(mat_files)} .mat files")


def write_checksums():
    checksums = {}
    for p in sorted(DATA_DIR.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.json":
            rel = str(p.relative_to(DATA_DIR))
            checksums[rel] = sha256_file(p)
    (DATA_DIR / "SHA256SUMS.json").write_text(json.dumps(checksums, indent=2))
    print(f"[Checksums] Recorded {len(checksums)} SHA-256 digests")


if __name__ == "__main__":
    fetch_era5()
    fetch_nstdb()
    fetch_zenodo_wang()
    fetch_simemg()
    write_checksums()
