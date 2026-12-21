"""Draw the object store schema as two PNGs: python tools/draw_store_schema.py io/schema/store.sql classes.png words.png (needs matplotlib)."""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

src = open(sys.argv[1]).read()
tables = {}
def split_top(body):
    parts, depth, cur = [], 0, ""
    for line in body.split("\n"):
        cur_line = line.split("--")[0]
        for ch in cur_line:
            if ch == "(": depth += 1
            if ch == ")": depth -= 1
            if ch == "," and depth == 0:
                parts.append(cur); cur = ""; continue
            cur += ch
        cur += " "
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]
for m in re.finditer(r"CREATE TABLE (\w+) \(", src):
    name, k, depth = m.group(1), m.end(), 1
    while depth:
        depth += {"(": 1, ")": -1}.get(src[k], 0); k += 1
    body = src[m.end():k - 1]
    cols = []
    for line in split_top(body):
        mm = re.match(r"(\w+)\s+(TEXT|INTEGER|REAL|BLOB|ANY)\b(.*)", line, re.S)
        if not mm or mm.group(1).upper() in ("PRIMARY", "UNIQUE", "CHECK", "FOREIGN"):
            continue
        col, typ, rest = mm.groups()
        pk = "PRIMARY KEY" in rest
        ref = re.search(r"REFERENCES (\w+)", rest)
        enum = re.search(r"CHECK \(\w+ IN \(([^)]*)\)\)", rest)
        t = typ.lower()
        if enum:
            vals = [v.strip(" '") for v in enum.group(1).split(",")]
            t = " | ".join(vals) if len(" | ".join(vals)) < 30 else " | ".join(vals[:2]) + " | …"
        cols.append((col, t, pk, ref.group(1) if ref else None))
    pkm = re.search(r"PRIMARY KEY \(([^)]*)\)", body)
    if pkm:
        keys = [x.strip() for x in pkm.group(1).split(",")]
        cols = [(c, t, p or c in keys, r) for c, t, p, r in cols]
    for fk in re.finditer(r"FOREIGN KEY \(([^)]*)\) REFERENCES (\w+)", body):   # a composite key: its columns without a reference of their own
        names = [x.strip() for x in fk.group(1).split(",")]
        cols = [(c, t, p, r or (fk.group(2) if c in names else None)) for c, t, p, r in cols]
    tables[name] = cols

groups = [
    ("The four classes", "#1240e0", ["object", "manifold", "field", "selection", "operator"]),
    ("Parts", "#0a7a4a", ["cells", "homology", "grid", "point_label", "factor", "array"]),
    ("How made", "#8a1a6a", ["input"]),
    ("Names", "#b05a00", ["subject", "acquisition", "ref"]),
    ("Code's, per connection", "#2a6a8a", ["operation"]),
    ("Allowed words", "#555555", ["object_class", "value_structure", "number_system", "bundle", "tensor_symmetry", "family", "toolbox", "linearity", "layout", "dtype"]),
    ("Transitional", "#999999", ["from_56", "from_56_name", "meta"]),
]
seen = {t for _, _, ts in groups for t in ts}
missing = [t for t in tables if t not in seen]
if missing:
    groups.append(("Other", "#888888", missing))

def draw(groupset, ncols, out, title):
    LH, HH, W, GAP = 0.30, 0.42, 5.6, 0.35
    colx = [i * (W + 0.35) for i in range(ncols)]
    coly = [0.0] * ncols
    placed = []
    for gname, colour, ts in groupset:
        for t in ts:
            if t not in tables:
                continue
            h = HH + LH * len(tables[t]) + 0.12
            i = coly.index(min(coly))
            placed.append((t, colour, gname, colx[i], coly[i], h))
            coly[i] += h + GAP
    H = max(coly)
    fig, ax = plt.subplots(figsize=(ncols * 4.1, H * 0.74 + 1.2))
    ax.set_xlim(-0.1, ncols * (W + 0.35)); ax.set_ylim(H + 0.9, -0.1); ax.axis("off")
    ax.text(0, -0.2 + 0.0, title, fontsize=15, weight="bold", va="bottom")
    ly = 0.55
    for gname, colour, _ in groupset:
        pass
    for t, colour, gname, x, y, h in placed:
        y += 0.6
        ax.add_patch(Rectangle((x, y), W, h, fc="white", ec="#333", lw=1.1))
        ax.add_patch(Rectangle((x, y), W, HH, fc=colour, ec="#333", lw=1.1))
        ax.text(x + 0.12, y + HH / 2, t, color="white", fontsize=11, weight="bold", va="center")
        ax.text(x + W - 0.12, y + HH / 2, gname, color="white", fontsize=8, va="center", ha="right")
        for k, (c, typ, pk, ref) in enumerate(tables[t]):
            yy = y + HH + 0.06 + LH * (k + 0.5)
            mark = "PK " if pk else ("FK " if ref else "   ")
            ax.text(x + 0.1, yy, mark + c, fontsize=8.2, family="monospace", va="center",
                    color="#8a1a1a" if (pk or ref) else "#111", weight="bold" if pk else "normal")
            right = ("→ " + ref) if ref else typ
            ax.text(x + W - 0.1, yy, right, fontsize=7.6, family="monospace", va="center", ha="right",
                    color="#8a1a1a" if ref else "#555")
    fig.savefig(out, dpi=120, bbox_inches="tight")

draw(groups[:5], 4, sys.argv[2], "Object store (io/schema/store.sql): the classes, their parts, how made, names")
draw(groups[5:], 4, sys.argv[3], "Object store (io/schema/store.sql): allowed words and transitional tables")
