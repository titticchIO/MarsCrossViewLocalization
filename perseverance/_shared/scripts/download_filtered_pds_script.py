from __future__ import annotations

import argparse
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


LINE_PATTERN = re.compile(r"-O\s+(?P<output>\S+)\s+(?P<url>https?://\S+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the subset of PDS files listed in a filtered ATLAS wget script."
    )
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Optional pause in seconds between downloads.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Retries per file before marking it as failed.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Network timeout in seconds.",
    )
    return parser.parse_args()


def iter_downloads(script_path: Path):
    for line_number, line in enumerate(
        script_path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
    ):
        match = LINE_PATTERN.search(line)
        if not match:
            continue
        output = Path(match.group("output").replace("./", ""))
        url = match.group("url")
        yield line_number, output, url


def download_one(url: str, output: Path, timeout: float, retries: int) -> tuple[bool, str]:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")

    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                with partial.open("wb") as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
            partial.replace(output)
            return True, "downloaded"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if partial.exists():
                partial.unlink()
            if attempt == retries:
                return False, f"failed: {exc}"
            time.sleep(min(2.0 * attempt, 10.0))

    return False, "failed"


def main() -> None:
    args = parse_args()
    downloads = list(iter_downloads(args.script))
    total = len(downloads)
    skipped = 0
    downloaded = 0
    failed = []

    print(f"Script: {args.script}")
    print(f"Files listed: {total}")

    for index, (line_number, output, url) in enumerate(downloads, start=1):
        if output.exists() and output.stat().st_size > 0:
            skipped += 1
            status = "skip"
        else:
            ok, status = download_one(
                url=url,
                output=output,
                timeout=args.timeout,
                retries=args.retries,
            )
            if ok:
                downloaded += 1
            else:
                failed.append((line_number, str(output), status))

        if index == 1 or index % 25 == 0 or index == total or status != "skip":
            print(
                f"[{index}/{total}] {status}: {output.name} "
                f"(downloaded={downloaded}, skipped={skipped}, failed={len(failed)})",
                flush=True,
            )
        if args.sleep > 0:
            time.sleep(args.sleep)

    print()
    print(f"Downloaded: {downloaded}")
    print(f"Skipped: {skipped}")
    print(f"Failed: {len(failed)}")
    if failed:
        failed_path = args.script.with_suffix(".failed.txt")
        failed_path.write_text(
            "\n".join(f"{line},{path},{reason}" for line, path, reason in failed) + "\n",
            encoding="utf-8",
        )
        print(f"Failed list: {failed_path}")


if __name__ == "__main__":
    main()
