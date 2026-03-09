from __future__ import annotations

import argparse
import csv
import html
import os
from pathlib import Path
from urllib.parse import quote


PREVIEW_LIMIT = 60


def print_status(message: str) -> None:
    print(message, flush=True)


def rel_to_url(workspace_root: Path, html_dir: Path, relpath: str) -> str:
    relpath = relpath.strip()
    if not relpath:
        return ""
    asset_path = (workspace_root / relpath).resolve()
    try:
        url_path = os.path.relpath(asset_path, html_dir.resolve()).replace(os.sep, "/")
    except ValueError:
        return asset_path.as_uri()
    return quote(url_path, safe="/:")


def safe_text(value: str) -> str:
    return html.escape(value.strip())


def build_card(row: dict[str, str], workspace_root: Path, html_dir: Path, index: int) -> str:
    ground_src = rel_to_url(workspace_root, html_dir, row.get("image_relpath", ""))
    mask_src = rel_to_url(workspace_root, html_dir, row.get("mask_relpath", ""))
    overhead_src = rel_to_url(workspace_root, html_dir, row.get("overhead_relpath", ""))

    image_name = safe_text(row.get("image_name", ""))
    pose_id = safe_text(row.get("pose_id", ""))
    split_orig = safe_text(row.get("split_orig", ""))
    split_general = safe_text(row.get("split_general_final", ""))
    split_horizon = safe_text(row.get("split_horizon_final", ""))
    conf = safe_text(row.get("loc_confidence_tier", ""))
    visual_tier = safe_text(row.get("mask_visual_tier", ""))
    horizon_tier = safe_text(row.get("mask_horizon_tier", ""))

    def image_block(title: str, src: str) -> str:
        if not src:
            return f'<div class="img-block"><div class="img-title">{title}</div><div class="missing">missing</div></div>'
        return (
            f'<div class="img-block"><div class="img-title">{title}</div>'
            f'<img loading="lazy" src="{src}" alt="{title}"></div>'
        )

    return (
        '<section class="card">'
        f'<div class="meta"><div><strong>{index + 1}.</strong> {image_name}</div>'
        f'<div><strong>pose:</strong> {pose_id}</div>'
        f'<div><strong>split_orig:</strong> {split_orig}</div>'
        f'<div><strong>general:</strong> {split_general} | <strong>horizon:</strong> {split_horizon}</div>'
        f'<div><strong>loc:</strong> {conf} | <strong>visual:</strong> {visual_tier} | <strong>horizon:</strong> {horizon_tier}</div></div>'
        '<div class="grid">'
        f"{image_block('Ground', ground_src)}"
        f"{image_block('Mask', mask_src)}"
        f"{image_block('Overhead', overhead_src)}"
        "</div></section>"
    )


def build_preview_html(rows: list[dict[str, str]], workspace_root: Path, html_dir: Path, title: str) -> str:
    cards = "\n".join(build_card(row, workspace_root, html_dir, index) for index, row in enumerate(rows))
    return f"""<!doctype html>
<html lang="it">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #f4efe7;
      --card: #fffaf2;
      --ink: #201d18;
      --muted: #6e6456;
      --line: #d9cfbf;
      --accent: #8a5725;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      background: radial-gradient(circle at top, #f8f3ec, var(--bg) 60%);
      color: var(--ink);
      font: 15px/1.45 Georgia, "Times New Roman", serif;
    }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    .intro {{ margin: 0 0 24px; color: var(--muted); }}
    .back {{ display: inline-block; margin-bottom: 18px; color: var(--accent); }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 16px;
      margin-bottom: 18px;
      box-shadow: 0 12px 24px rgba(52, 40, 24, 0.08);
    }}
    .meta {{ margin-bottom: 12px; display: grid; gap: 4px; color: var(--muted); }}
    .grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }}
    .img-block {{ border: 1px solid var(--line); border-radius: 14px; overflow: hidden; background: #fff; }}
    .img-title {{ padding: 8px 10px; font-weight: 700; color: var(--accent); border-bottom: 1px solid var(--line); background: #fbf6ed; }}
    img {{ display: block; width: 100%; height: auto; aspect-ratio: 1 / 1; object-fit: contain; background: #ece5d9; }}
    .missing {{ aspect-ratio: 1 / 1; display: grid; place-items: center; color: var(--muted); background: #ece5d9; }}
    @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <a class="back" href="./index.html">Torna all'indice</a>
  <h1>{html.escape(title)}</h1>
  <p class="intro">Preview veloce delle coppie ground / mask / overhead.</p>
  {cards}
</body>
</html>
"""


def build_index_html(entries: list[tuple[str, str, int]]) -> str:
    items = "\n".join(
        f'<li><a href="{html.escape(filename)}">{html.escape(label)}</a> <span>({count} righe mostrate)</span></li>'
        for filename, label, count in entries
    )
    return f"""<!doctype html>
<html lang="it">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dataset Preview Index</title>
  <style>
    :root {{
      --bg: #f4efe7;
      --card: #fffaf2;
      --ink: #201d18;
      --muted: #6e6456;
      --line: #d9cfbf;
      --accent: #8a5725;
    }}
    body {{
      margin: 0;
      padding: 32px;
      background: radial-gradient(circle at top, #f8f3ec, var(--bg) 60%);
      color: var(--ink);
      font: 16px/1.5 Georgia, "Times New Roman", serif;
    }}
    .wrap {{
      max-width: 860px;
      margin: 0 auto;
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 20px;
      padding: 24px;
      box-shadow: 0 16px 32px rgba(52, 40, 24, 0.08);
    }}
    h1 {{ margin: 0 0 8px; }}
    p {{ color: var(--muted); }}
    ul {{ padding-left: 20px; }}
    li {{ margin-bottom: 10px; }}
    a {{ color: var(--accent); font-weight: 700; text-decoration: none; }}
    span {{ color: var(--muted); }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Preview Dataset Cross-View</h1>
    <p>Indice rapido dei subset disponibili.</p>
    <ul>
      {items}
    </ul>
  </div>
</body>
</html>
"""


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Crea una preview HTML per tutti i CSV finali con overhead e un indice di navigazione."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=workspace_root / "mapping" / "final_splits_with_overhead",
        help="Cartella con i CSV finali e overhead.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace_root / "mapping" / "previews",
        help="Cartella di output per le preview HTML.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=PREVIEW_LIMIT,
        help="Numero massimo di righe da mostrare per ogni subset.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = Path(__file__).resolve().parents[1]

    if not args.input_dir.exists():
        raise SystemExit(f"Cartella input non trovata: {args.input_dir}")

    csv_paths = sorted(path for path in args.input_dir.glob("*.csv") if path.is_file())
    if not csv_paths:
        raise SystemExit(f"Nessun CSV trovato in: {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    index_entries: list[tuple[str, str, int]] = []
    for csv_path in csv_paths:
        rows = read_rows(csv_path)[: args.limit]
        preview_name = f"{csv_path.stem}.html"
        preview_path = args.output_dir / preview_name
        title = f"{csv_path.name} ({len(rows)} righe)"
        preview_path.write_text(build_preview_html(rows, workspace_root, args.output_dir, title), encoding="utf-8")
        index_entries.append((preview_name, csv_path.name, len(rows)))
        print_status(f"Preview creata: {preview_path}")

    index_path = args.output_dir / "index.html"
    index_path.write_text(build_index_html(index_entries), encoding="utf-8")
    print_status(f"Indice salvato in: {index_path}")


if __name__ == "__main__":
    main()
