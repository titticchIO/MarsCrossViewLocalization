from __future__ import annotations

import argparse
import csv
import html
import os
import random
from pathlib import Path
from urllib.parse import quote


def print_status(message: str) -> None:
    print(message, flush=True)


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description="Genera una preview HTML di un CSV finale del dataset cross-view."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=workspace_root / "mapping" / "final_splits_with_overhead" / "train_general_final.csv",
        help="CSV da visualizzare.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=workspace_root / "mapping" / "preview_train_general.html",
        help="HTML di output.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=60,
        help="Numero massimo di righe da mostrare.",
    )
    parser.add_argument(
        "--random-sample",
        action="store_true",
        help="Mostra un campione casuale invece delle prime righe.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed del campionamento casuale.",
    )
    return parser.parse_args()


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

    split_orig = safe_text(row.get("split_orig", ""))
    split_general = safe_text(row.get("split_general_final", ""))
    split_horizon = safe_text(row.get("split_horizon_final", ""))
    image_name = safe_text(row.get("image_name", ""))
    pose_id = safe_text(row.get("pose_id", ""))
    loc_source = safe_text(row.get("loc_match_source", ""))
    conf = safe_text(row.get("loc_confidence_tier", ""))
    visual_tier = safe_text(row.get("mask_visual_tier", ""))
    horizon_tier = safe_text(row.get("mask_horizon_tier", ""))
    azimuth = safe_text(row.get("lbl_fixed_instrument_azimuth", ""))
    elevation = safe_text(row.get("lbl_fixed_instrument_elevation", ""))

    meta_lines = [
        f"<div><strong>{index + 1}.</strong> {image_name}</div>",
        f"<div><strong>split_orig:</strong> {split_orig}</div>",
        f"<div><strong>general:</strong> {split_general} | <strong>horizon:</strong> {split_horizon}</div>",
        f"<div><strong>pose:</strong> {pose_id}</div>",
        f"<div><strong>loc:</strong> {loc_source} / {conf}</div>",
        f"<div><strong>visual:</strong> {visual_tier} | <strong>horizon:</strong> {horizon_tier}</div>",
        f"<div><strong>azimuth:</strong> {azimuth} | <strong>elevation:</strong> {elevation}</div>",
    ]

    def image_block(title: str, src: str) -> str:
        if not src:
            return f'<div class="img-block"><div class="img-title">{title}</div><div class="missing">missing</div></div>'
        return (
            f'<div class="img-block">'
            f'<div class="img-title">{title}</div>'
            f'<img loading="lazy" src="{src}" alt="{title}">'
            f"</div>"
        )

    return (
        '<section class="card">'
        f'<div class="meta">{"".join(meta_lines)}</div>'
        '<div class="grid">'
        f"{image_block('Ground', ground_src)}"
        f"{image_block('Mask', mask_src)}"
        f"{image_block('Overhead', overhead_src)}"
        "</div>"
        "</section>"
    )


def build_html(rows: list[dict[str, str]], workspace_root: Path, html_dir: Path, title: str) -> str:
    cards = "\n".join(build_card(row, workspace_root, html_dir, index) for index, row in enumerate(rows))
    return f"""<!doctype html>
<html lang="it">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f3efe5;
      --card: #fffaf2;
      --ink: #1d1b17;
      --muted: #6b6255;
      --line: #d8cdbb;
      --accent: #905b2a;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      background: radial-gradient(circle at top, #f6f1e8, var(--bg) 60%);
      color: var(--ink);
      font: 15px/1.45 Georgia, "Times New Roman", serif;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 28px;
    }}
    .intro {{
      margin: 0 0 24px;
      color: var(--muted);
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 16px;
      margin-bottom: 18px;
      box-shadow: 0 14px 30px rgba(61, 47, 28, 0.08);
    }}
    .meta {{
      margin-bottom: 12px;
      display: grid;
      gap: 4px;
      color: var(--muted);
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }}
    .img-block {{
      border: 1px solid var(--line);
      border-radius: 14px;
      overflow: hidden;
      background: #fff;
    }}
    .img-title {{
      padding: 8px 10px;
      font-weight: 700;
      color: var(--accent);
      border-bottom: 1px solid var(--line);
      background: #fbf6ed;
    }}
    img {{
      display: block;
      width: 100%;
      height: auto;
      aspect-ratio: 1 / 1;
      object-fit: contain;
      background: #ece5d9;
    }}
    .missing {{
      aspect-ratio: 1 / 1;
      display: grid;
      place-items: center;
      color: var(--muted);
      background: #ece5d9;
    }}
    @media (max-width: 900px) {{
      .grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p class="intro">Preview veloce delle coppie ground / mask / overhead.</p>
  {cards}
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    workspace_root = Path(__file__).resolve().parents[1]

    if not args.input.exists():
        raise SystemExit(f"CSV non trovato: {args.input}")

    with args.input.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if args.random_sample and rows:
        rng = random.Random(args.seed)
        sample_size = min(args.limit, len(rows))
        rows = rng.sample(rows, sample_size)
    else:
        rows = rows[: args.limit]

    title = f"Preview {args.input.name} ({len(rows)} righe)"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    html_text = build_html(rows, workspace_root, args.output.parent, title)
    args.output.write_text(html_text, encoding="utf-8")

    print_status(f"Preview HTML salvata in: {args.output}")
    print_status(f"Righe mostrate: {len(rows)}")


if __name__ == "__main__":
    main()
