from __future__ import annotations

import argparse
import os
import threading
from collections import defaultdict
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from queue import Queue
from typing import Optional
from urllib.parse import urldefrag, urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://planetarydata.jpl.nasa.gov/img/data/msl/"
OUT_ROOT = Path("pds_msl_labels")
SURFACE_SUBPATH = "DATA/RDR/SURFACE/"
PREFERRED_VARIANT = "DRCL"
VARIANT_PRIORITY = ("DRCL", "DRCX", "DRLX", "DRXX")
FILE_EXTENSIONS = {".lbl"}

DEFAULT_WORKERS = min(8, max(4, os.cpu_count() or 4))
DEFAULT_START_VOLUME = 1
DEFAULT_END_VOLUME = 32
DEFAULT_LOG_FILE = Path("scarica.log")

CONNECT_TIMEOUT = 10
PAGE_READ_TIMEOUT = 30
FILE_READ_TIMEOUT = 60
CHUNK_SIZE = 256 * 1024
DIRECTORY_PROGRESS_EVERY = 250
LABEL_PROGRESS_EVERY = 100

THREAD_LOCAL = threading.local()


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag != "a":
            return

        for name, value in attrs:
            if name == "href" and value:
                self.links.append(value)
                break


class EventLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("w", encoding="utf-8", buffering=1)

    def log(self, message: str) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}"
        with self.lock:
            print(line, flush=True)
            self.handle.write(line + "\n")

    def close(self) -> None:
        with self.lock:
            self.handle.close()


def extract_volume_name(url: str) -> str:
    relative = url.removeprefix(BASE)
    return relative.split("/", 1)[0]


class CrawlState:
    def __init__(self, logger: EventLogger) -> None:
        self.logger = logger
        self.lock = threading.Lock()
        self.visited_dirs: set[str] = set()
        self.seen_labels: set[str] = set()
        self.directories = 0
        self.discovered_labels = 0
        self.downloaded_labels = 0
        self.skipped_labels = 0
        self.errors: list[str] = []
        self.pending_directories_by_volume: dict[str, int] = defaultdict(int)
        self.selected_by_volume: dict[str, int] = defaultdict(int)
        self.downloaded_by_volume: dict[str, int] = defaultdict(int)
        self.skipped_by_volume: dict[str, int] = defaultdict(int)
        self.errors_by_volume: dict[str, int] = defaultdict(int)
        self.completed_volumes: set[str] = set()

    def add_directory(self, url: str) -> bool:
        progress_message: Optional[str] = None
        with self.lock:
            if url in self.visited_dirs:
                return False

            volume = extract_volume_name(url)
            self.visited_dirs.add(url)
            self.directories += 1
            self.pending_directories_by_volume[volume] += 1

            if self.directories % DIRECTORY_PROGRESS_EVERY == 0:
                progress_message = f"[crawl] Directory visitate: {self.directories}"

        if progress_message:
            self.logger.log(progress_message)

        return True

    def finish_directory(self, url: str) -> None:
        completion_message: Optional[str] = None
        with self.lock:
            volume = extract_volume_name(url)
            self.pending_directories_by_volume[volume] -= 1

            if (
                self.pending_directories_by_volume[volume] == 0
                and volume not in self.completed_volumes
            ):
                self.completed_volumes.add(volume)
                completion_message = (
                    f"[volume] Completato {volume}: "
                    f"file selezionati={self.selected_by_volume[volume]}, "
                    f"file scaricati={self.downloaded_by_volume[volume]}, "
                    f"file gia presenti={self.skipped_by_volume[volume]}, "
                    f"errori={self.errors_by_volume[volume]}"
                )

        if completion_message:
            self.logger.log(completion_message)

    def add_label(self, url: str) -> bool:
        progress_message: Optional[str] = None
        with self.lock:
            if url in self.seen_labels:
                return False

            volume = extract_volume_name(url)
            self.seen_labels.add(url)
            self.discovered_labels += 1
            self.selected_by_volume[volume] += 1

            if self.discovered_labels % LABEL_PROGRESS_EVERY == 0:
                progress_message = f"[crawl] File selezionati: {self.discovered_labels}"

        if progress_message:
            self.logger.log(progress_message)

        return True

    def record_download(self, url: str) -> None:
        progress_message: Optional[str] = None
        with self.lock:
            volume = extract_volume_name(url)
            self.downloaded_labels += 1
            self.downloaded_by_volume[volume] += 1

            if self.downloaded_labels % LABEL_PROGRESS_EVERY == 0:
                progress_message = f"[download] File scaricati: {self.downloaded_labels}"

        if progress_message:
            self.logger.log(progress_message)

    def record_skip(self, url: str) -> None:
        with self.lock:
            volume = extract_volume_name(url)
            self.skipped_labels += 1
            self.skipped_by_volume[volume] += 1

    def record_error(self, message: str, url: Optional[str] = None) -> None:
        with self.lock:
            self.errors.append(message)
            if url is not None:
                volume = extract_volume_name(url)
                self.errors_by_volume[volume] += 1

        self.logger.log(f"[errore] {message}")


def build_session(pool_size: int) -> requests.Session:
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=pool_size,
        pool_maxsize=pool_size,
    )

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def get_session(pool_size: int) -> requests.Session:
    session = getattr(THREAD_LOCAL, "session", None)
    if session is None:
        session = build_session(pool_size)
        THREAD_LOCAL.session = session
    return session


def normalize_link(current_url: str, href: str, base_prefix: str) -> Optional[str]:
    href = href.strip()
    if not href or href in {"../", "/"} or href.startswith(("?", "#")):
        return None

    absolute = urljoin(current_url, href)
    absolute, _ = urldefrag(absolute)

    if "?" in absolute:
        absolute = absolute.split("?", 1)[0]

    if not absolute.startswith(base_prefix):
        return None

    filename = absolute.rsplit("/", 1)[-1]
    extension = Path(filename).suffix.lower()
    if absolute.endswith("/") or extension in FILE_EXTENSIONS:
        return absolute

    return None


def list_targets(url: str, base_prefix: str, workers: int) -> list[str]:
    session = get_session(workers)
    with session.get(url, timeout=(CONNECT_TIMEOUT, PAGE_READ_TIMEOUT)) as response:
        response.raise_for_status()
        parser = LinkParser()
        parser.feed(response.text)

    targets: list[str] = []
    for href in parser.links:
        link = normalize_link(url, href, base_prefix)
        if link is not None:
            targets.append(link)

    return targets


def parse_product_file(url: str) -> tuple[str, str, str]:
    filename = url.rsplit("/", 1)[-1]
    stem, dot, extension = filename.rpartition(".")
    if not dot:
        raise ValueError(f"Estensione mancante per {filename}")

    base_name, separator, variant = stem.rpartition("_")
    if not separator:
        return stem, "", f".{extension.lower()}"

    return base_name, variant.upper(), f".{extension.lower()}"


def choose_variant(variants: set[str]) -> str:
    for variant in VARIANT_PRIORITY:
        if variant in variants:
            return variant

    return sorted(variants)[0]


def select_files(file_links: list[str]) -> list[str]:
    grouped: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

    for link in file_links:
        base_name, variant, _ = parse_product_file(link)
        grouped[base_name][variant].append(link)

    selected: list[str] = []
    for base_name in sorted(grouped):
        variants = grouped[base_name]
        chosen_variant = choose_variant(set(variants))

        chosen_links = sorted(
            variants[chosen_variant],
            key=lambda item: (Path(item.rsplit("/", 1)[-1]).suffix.lower(), item),
        )
        selected.extend(chosen_links)

    return selected


def download_file(session: requests.Session, url: str, out_path: Path) -> bool:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        return False

    tmp_path = out_path.with_suffix(out_path.suffix + ".part")

    with session.get(
        url,
        timeout=(CONNECT_TIMEOUT, FILE_READ_TIMEOUT),
        stream=True,
    ) as response:
        response.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    handle.write(chunk)

    tmp_path.replace(out_path)
    return True


def crawl_worker(
    directory_queue: Queue,
    local_root: Path,
    base_prefix: str,
    workers: int,
    state: CrawlState,
) -> None:
    session = get_session(workers)

    while True:
        url = directory_queue.get()
        if url is None:
            directory_queue.task_done()
            return

        try:
            targets = list_targets(url, base_prefix, workers)
            file_links: list[str] = []

            for link in targets:
                if link.endswith("/"):
                    if state.add_directory(link):
                        directory_queue.put(link)
                    continue

                file_links.append(link)

            for link in select_files(file_links):
                if not state.add_label(link):
                    continue

                rel = link.removeprefix(base_prefix)
                out_path = local_root / rel

                try:
                    if download_file(session, link, out_path):
                        state.record_download(link)
                    else:
                        state.record_skip(link)
                except Exception as exc:
                    state.record_error(f"Download fallito per {link}: {exc}", link)
        except Exception as exc:
            state.record_error(f"Crawl fallito per {url}: {exc}", url)
        finally:
            state.finish_directory(url)
            directory_queue.task_done()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scarica solo i file .LBL da DATA/RDR/SURFACE dei volumi MSLMST."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Numero di worker concorrenti (default: {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--start-volume",
        type=int,
        default=DEFAULT_START_VOLUME,
        help=f"Primo volume da esplorare (default: {DEFAULT_START_VOLUME})",
    )
    parser.add_argument(
        "--end-volume",
        type=int,
        default=DEFAULT_END_VOLUME,
        help=f"Ultimo volume da esplorare (default: {DEFAULT_END_VOLUME})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_ROOT,
        help=f"Cartella di output (default: {OUT_ROOT})",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=DEFAULT_LOG_FILE,
        help=f"File di log del crawl (default: {DEFAULT_LOG_FILE})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.start_volume < 1 or args.end_volume < args.start_volume:
        raise SystemExit("Intervallo volumi non valido.")

    workers = max(1, args.workers)
    volumes = [f"MSLMST_{i:04d}/" for i in range(args.start_volume, args.end_volume + 1)]
    directory_queue: Queue = Queue()
    logger = EventLogger(args.log_file)
    state = CrawlState(logger)

    args.out.mkdir(parents=True, exist_ok=True)

    try:
        logger.log(
            f"Avvio crawl con {workers} worker sui volumi "
            f"{args.start_volume}-{args.end_volume}"
        )
        logger.log(f"Log salvato in {args.log_file.resolve()}")

        for volume in volumes:
            surface_url = urljoin(urljoin(BASE, volume), SURFACE_SUBPATH)
            logger.log(f"[seed] {surface_url}")
            if state.add_directory(surface_url):
                directory_queue.put(surface_url)

        threads = [
            threading.Thread(
                target=crawl_worker,
                args=(directory_queue, args.out, BASE, workers, state),
                daemon=True,
            )
            for _ in range(workers)
        ]

        for thread in threads:
            thread.start()

        directory_queue.join()

        for _ in threads:
            directory_queue.put(None)

        for thread in threads:
            thread.join()

        logger.log("Completato.")
        logger.log(f"Directory visitate: {state.directories}")
        logger.log(f"File selezionati: {state.discovered_labels}")
        logger.log(f"File scaricati: {state.downloaded_labels}")
        logger.log(f"File gia presenti: {state.skipped_labels}")
        logger.log(f"Errori: {len(state.errors)}")

        if state.errors:
            logger.log("Primi errori:")
            for message in state.errors[:10]:
                logger.log(f"- {message}")
    finally:
        logger.close()


if __name__ == "__main__":
    main()
