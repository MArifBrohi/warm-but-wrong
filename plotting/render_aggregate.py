"""Render the archived SPT interactions to SVG and a Markdown table."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    with (ROOT / "results/primary/contrasts.tsv").open(newline="") as stream:
        rows = {r["test"]: r for r in csv.DictReader(stream, delimiter="\t") if r["headline"] == "true"}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    draw = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="315" viewBox="0 0 760 315" role="img" aria-labelledby="title">', '<title id="title">Guard-selected SPT interactions and saved 95% intervals</title>', '<rect width="760" height="315" fill="#f8fafb"/>',
            '<g font-family="sans-serif" font-size="18" fill="#142b3c">', '<text x="30" y="41" font-size="23" font-weight="bold">SPT interaction on jointly answered E items</text>']
    tbl = ["| Study | Items | DiD (pp) | Saved 95% interval (pp) |", "|---|---:|---:|---:|"]
    def x(v):
        return 245 + (v + 10) * 5.5
    for tick in (0, 20, 40, 60, 80):
        t = x(tick)
        draw.extend([f'<line x1="{t}" y1="77" x2="{t}" y2="238" stroke="{"#526979" if tick==0 else "#d4e0e3"}"/>',
                     f'<text x="{t}" y="265" text-anchor="middle">{tick}</text>'])
    for i, (key, name) in enumerate((("H3a", "Original SPT"), ("C2-H3", "C2 SPT repeat"))):
        r = rows[key]
        d = float(r["DiD_pp"])
        lo, hi = [100 * a for a in json.loads(r["DiD_ci95"])]
        assert lo <= d <= hi
        n = int(r["n"])
        y = 118 + i * 78
        color = "#08695f" if i == 0 else "#644891"
        draw.extend([f'<text x="30" y="{y}" font-weight="bold">{name}</text>',
                     f'<text x="30" y="{y+23}" font-size="15">n = {n}</text>',
                     f'<line x1="{x(lo)}" y1="{y}" x2="{x(hi)}" y2="{y}" stroke="{color}" stroke-width="4"/>',
                     f'<circle cx="{x(d)}" cy="{y}" r="7" fill="{color}"/>',
                     f'<text x="{x(d)}" y="{y-13}" text-anchor="middle">{d:+.2f}</text>'])
        tbl.append(f"| {name} | {n} | {d:+.2f} | [{lo:.2f}, {hi:.2f}] |")
    draw.extend(['<text x="474" y="296" text-anchor="middle">Warm minus neutral comparative benefit (pp)</text>', '</g></svg>'])
    (args.out_dir / "spt-interactions.svg").write_text("\n".join(draw) + "\n")
    (args.out_dir / "spt-interactions.md").write_text("\n".join(tbl) + "\n")


if __name__ == "__main__":
    main()
