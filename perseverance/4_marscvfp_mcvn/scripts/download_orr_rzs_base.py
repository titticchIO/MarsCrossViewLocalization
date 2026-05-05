from __future__ import annotations
# --- bootstrap: espone ogni src/ e scripts/ di fase su sys.path ---
import sys as _sys
from pathlib import Path as _Path
_PERS = _Path(__file__).resolve().parents[2]
for _d in sorted(_PERS.glob('*/src')) + sorted(_PERS.glob('*/scripts')):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
# --- fine bootstrap ---


import argparse
import csv
import re
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


from MarsCVFP.pds import PdsRgbRaster


WGET_LINE_RE = re.compile(
    r"-O\s+\./(?P<directory>[^/]+)/(?P<name>[^\s]+)\s+(?P<url>https?://\S+)",
    re.IGNORECASE,
)

RZS_STEM_RE = re.compile(
    r"^(?P<prefix>.+?)_(?P<sol>\d{4})_RZS_(?P<sitedrive>\d{7})_ORR_(?P<side>[LR])_(?P<scale>.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProductPair:
    stem: str
    prefix: str
    sol: str
    site: int
    drive: int
    side: str
    scale: str
    map_line: float
    map_sample: float
    img_url: str
    xml_url: str

    @property
    def sitedrive(self) -> str:
        return f"{self.site:03d}{self.drive:04d}"


def parse_best_interp(path: Path) -> dict[tuple[int, int], tuple[float, float]]:
    poses: dict[tuple[int, int], tuple[float, float]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            frame = (row.get("frame") or row.get("coord_frame") or "").upper()
            if frame and frame != "ROVER":
                continue
            try:
                site = int(float(row.get("site") or row.get("loc_site") or row.get("LOCATION_SITE_INDEX") or ""))
                drive = int(float(row.get("drive") or row.get("loc_drive") or row.get("LOCATION_DRIVE_INDEX") or ""))
                line = float(row.get("map_pixel_line") or row.get("center_map_pixel_line") or "")
                sample = float(row.get("map_pixel_sample") or row.get("center_map_pixel_sample") or "")
            except ValueError:
                continue
            poses[(site, drive)] = (line, sample)
    return poses


def collect_rzs_pairs(script_path: Path, poses: dict[tuple[int, int], tuple[float, float]], width: int, height: int) -> list[ProductPair]:
    by_stem: dict[str, dict[str, str]] = {}
    for line in script_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = WGET_LINE_RE.search(line)
        if not match:
            continue
        name = match.group("name")
        stem = Path(name).stem
        suffix = Path(name).suffix.lower()
        if not RZS_STEM_RE.match(stem):
            continue
        by_stem.setdefault(stem, {})[suffix] = match.group("url")

    pairs: list[ProductPair] = []
    for stem, urls in by_stem.items():
        if ".img" not in urls or ".xml" not in urls:
            continue
        match = RZS_STEM_RE.match(stem)
        if not match:
            continue
        data = match.groupdict()
        sitedrive = data["sitedrive"]
        site = int(sitedrive[:3])
        drive = int(sitedrive[3:])
        pose = poses.get((site, drive))
        if pose is None:
            continue
        line, sample = pose
        if not (0 <= line < height and 0 <= sample < width):
            continue
        pairs.append(
            ProductPair(
                stem=stem,
                prefix=data["prefix"],
                sol=data["sol"],
                site=site,
                drive=drive,
                side=data["side"].upper(),
                scale=data["scale"],
                map_line=line,
                map_sample=sample,
                img_url=urls[".img"],
                xml_url=urls[".xml"],
            )
        )
    return pairs


def pair_preference(pair: ProductPair) -> tuple[int, int, int, str, str]:
    scale = pair.scale.upper()
    prefix = pair.prefix.upper()
    return (
        0 if "45M01CM" in scale else 1,
        0 if prefix == "N_LRGB" else 1,
        0 if pair.side == "L" else 1,
        pair.sol,
        pair.scale,
    )


def select_one_per_pose(pairs: list[ProductPair]) -> list[ProductPair]:
    selected: dict[tuple[int, int], ProductPair] = {}
    for pair in sorted(pairs, key=pair_preference):
        selected.setdefault((pair.site, pair.drive), pair)
    return sorted(selected.values(), key=lambda pair: (pair.site, pair.drive, pair.sol, pair.scale))


def write_manifest(pairs: list[ProductPair], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "stem",
        "prefix",
        "sol",
        "site",
        "drive",
        "sitedrive",
        "side",
        "scale",
        "map_pixel_line",
        "map_pixel_sample",
        "img_url",
        "xml_url",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for pair in pairs:
            writer.writerow(
                {
                    "stem": pair.stem,
                    "prefix": pair.prefix,
                    "sol": pair.sol,
                    "site": pair.site,
                    "drive": pair.drive,
                    "sitedrive": pair.sitedrive,
                    "side": pair.side,
                    "scale": pair.scale,
                    "map_pixel_line": f"{pair.map_line:.3f}",
                    "map_pixel_sample": f"{pair.map_sample:.3f}",
                    "img_url": pair.img_url,
                    "xml_url": pair.xml_url,
                }
            )


def free_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def download_url(url: str, output_path: Path, timeout: int, retries: int) -> tuple[bool, str, int]:
    if output_path.exists() and output_path.stat().st_size > 0:
        return True, "exists", output_path.stat().st_size

    output_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = output_path.with_suffix(output_path.suffix + ".part")
    last_error = ""
    for attempt in range(retries + 1):
        try:
            headers = {"User-Agent": "MarsCrossViewLocalization/1.0"}
            mode = "wb"
            existing = 0
            if part_path.exists() and part_path.stat().st_size > 0:
                existing = part_path.stat().st_size
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", None)
                if existing > 0 and status != 206:
                    mode = "wb"
                    existing = 0
                with part_path.open(mode + "") as handle:
                    shutil.copyfileobj(response, handle)
            part_path.replace(output_path)
            return True, "downloaded", output_path.stat().st_size
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = str(exc)
            if attempt < retries:
                time.sleep(2.0 * (attempt + 1))
    return False, last_error, 0


def download_pairs(
    pairs: list[ProductPair],
    output_dir: Path,
    min_free_gb: float,
    timeout: int,
    retries: int,
    max_new_gb: float | None = None,
) -> None:
    log_path = output_dir / "download_log.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_exists = log_path.exists()
    max_new_bytes = None if max_new_gb is None else int(max_new_gb * 1024**3)
    new_bytes = 0
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        fieldnames = ["stem", "kind", "filename", "ok", "status", "size_mb", "free_gb"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not log_exists:
            writer.writeheader()

        ok_count = 0
        fail_count = 0
        for index, pair in enumerate(pairs, start=1):
            for kind, url in (("IMG", pair.img_url), ("xml", pair.xml_url)):
                filename = f"{pair.stem}.{kind}"
                target = output_dir / filename
                if max_new_bytes is not None and new_bytes >= max_new_bytes and not target.exists():
                    print(
                        f"STOP: downloaded {new_bytes / 1024**3:.2f} GB this session, "
                        f"max is {max_new_gb:.2f} GB"
                    )
                    print(f"Output dir: {output_dir}")
                    return
                remaining = free_gb(output_dir)
                if remaining < min_free_gb and not target.exists():
                    print(f"STOP: free space {remaining:.2f} GB is below reserve {min_free_gb:.2f} GB")
                    print(f"Output dir: {output_dir}")
                    return
                ok, status, size = download_url(url, target, timeout=timeout, retries=retries)
                remaining_after = free_gb(output_dir)
                writer.writerow(
                    {
                        "stem": pair.stem,
                        "kind": kind,
                        "filename": filename,
                        "ok": int(ok),
                        "status": status,
                        "size_mb": f"{size / 1024 / 1024:.2f}",
                        "free_gb": f"{remaining_after:.2f}",
                    }
                )
                handle.flush()
                if ok:
                    ok_count += 1
                    print(
                        f"OK {index:04d}/{len(pairs):04d} {kind:>3} {filename} "
                        f"{size / 1024 / 1024:.2f} MB free={remaining_after:.2f} GB ({status})"
                    )
                else:
                    fail_count += 1
                    print(f"FAIL {index:04d}/{len(pairs):04d} {kind:>3} {filename}: {status}")
                if ok and status == "downloaded":
                    new_bytes += size
        print(f"Done. OK files={ok_count}, failed files={fail_count}, output={output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download base ORR RZS products from an ATLAS wget script to an external disk."
    )
    parser.add_argument("--orto-script", type=Path, default=Path("orto.sh"))
    parser.add_argument("--best-interp", type=Path, default=Path("perseverance/1_dataset/mapping/manifests/best_interp.csv"))
    parser.add_argument("--orbital-img", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"))
    parser.add_argument("--orbital-xml", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"))
    parser.add_argument("--output-dir", type=Path, default=Path(r"D:\mars_orr_rzs_base"))
    parser.add_argument("--manifest", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_download_manifests/orr_rzs_base_download_manifest.csv"))
    parser.add_argument("--all-variants", action="store_true", help="Download every RZS variant instead of one preferred RZS per pose.")
    parser.add_argument("--max-products", type=int, default=None, help="Limit selected RZS products, useful for staged downloads.")
    parser.add_argument("--max-new-gb", type=float, default=None, help="Stop after downloading this many new GB in the current run.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=20.0, help="Stop before going below this free-space reserve.")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args()

    orbital = PdsRgbRaster(args.orbital_img, args.orbital_xml)
    poses = parse_best_interp(args.best_interp)
    pairs = collect_rzs_pairs(args.orto_script, poses, width=orbital.width, height=orbital.height)
    selected = sorted(pairs, key=lambda pair: (pair.site, pair.drive, pair.sol, pair.scale))
    if not args.all_variants:
        selected = select_one_per_pose(selected)
    if args.max_products is not None:
        selected = selected[: args.max_products]

    write_manifest(selected, args.manifest)

    print(f"RZS complete products inside HiRISE: {len(pairs)}")
    print(f"Selected products: {len(selected)} ({'all variants' if args.all_variants else 'one preferred variant per pose'})")
    if args.max_new_gb is not None:
        print(f"Session download cap: {args.max_new_gb:.2f} GB")
    print(f"Manifest: {args.manifest}")
    print(f"Output dir: {args.output_dir}")
    print(f"Free space now: {free_gb(args.output_dir):.2f} GB")
    if args.dry_run:
        for pair in selected[:20]:
            print(f"{pair.stem}  site_drive={pair.sitedrive}  scale={pair.scale}")
        if len(selected) > 20:
            print(f"... {len(selected) - 20} more")
        return

    download_pairs(
        selected,
        output_dir=args.output_dir,
        min_free_gb=args.min_free_gb,
        timeout=args.timeout,
        retries=args.retries,
        max_new_gb=args.max_new_gb,
    )


if __name__ == "__main__":
    main()
