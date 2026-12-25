"""L16: draw the reliability curve from the calibration note."""
import math
from pathlib import Path

note = sorted(Path("docs/experiments/liston").glob("*_calibration.md"))[-1]
points = []
for line in note.read_text(encoding="utf-8").splitlines():
    cells = [c.strip() for c in line.strip("|").split("|")]
    if len(cells) == 4 and " to " in cells[0]:
        points.append((float(cells[2]), float(cells[3]), int(cells[1])))

LOW = 0.00001  # log axes, because most estimates are tiny


def pos(v):
    return 70 + 320 * (math.log10(max(v, LOW)) - math.log10(LOW)) / -math.log10(LOW)


def flip(v):
    return 460 - pos(v)


parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 460 460" font-family="sans-serif" font-size="11">',
         '<rect width="460" height="460" fill="white"/>',
         '<text x="70" y="30" font-size="15">Reliability, xgboost_f4_v1 (later half of validation)</text>',
         f'<line x1="{pos(LOW)}" y1="{flip(LOW)}" x2="{pos(1)}" y2="{flip(1)}" stroke="#999" stroke-dasharray="4"/>']
for e in range(-5, 1):
    v = 10.0 ** e
    parts.append(f'<text x="{pos(v)}" y="405" text-anchor="middle">{v:g}</text>')
    parts.append(f'<text x="62" y="{flip(v) + 4}" text-anchor="end">{v:g}</text>')
path = " ".join(f"{pos(p)},{flip(o)}" for p, o, _ in points)
parts.append(f'<polyline points="{path}" fill="none" stroke="#1456b8" stroke-width="2"/>')
parts += [f'<circle cx="{pos(p)}" cy="{flip(o)}" r="4" fill="#1456b8"><title>{n} rows</title></circle>' for p, o, n in points]
parts += ['<text x="230" y="430" text-anchor="middle">Mean estimate (log scale)</text>',
          '<text x="16" y="230" text-anchor="middle" transform="rotate(-90 16 230)">Observed fraud rate (log scale)</text>',
          '<text x="70" y="448">Dashed line: perfect. Values below 0.00001 are drawn at the edge.</text>', '</svg>']

out = note.with_suffix(".svg")
out.write_text("\n".join(parts), encoding="utf-8")
print("wrote", out, "with", len(points), "points")
