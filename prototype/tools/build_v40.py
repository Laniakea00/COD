"""v40 of the 4D page (on top of v39):
  * the plan / fact switch sits in the timeline panel itself (segmented «План | Факт» in its right column);
    the old floating button beside the panel was hidden below 1200 px window width;
  * on the construction site view only our data centre (stage I and the stage II outlines) and the base
    (ground, trees) are shown: the other data centres of the campus (Firebird, future plots) and the existing
    500/35 kV substation are hidden there; the campus overview is unchanged;
  * stage II halls 2-AF03 / 2-AF04 moved with the stage I halls: v35 moved 1-AF01/02 by +28.33 m along the rows
    and +0.35 m across (from the surveys), which left 2-AF03 0.7 m from 1-AF02 instead of the 29 m gap of the
    general plan; the same shift restores that gap.

Usage: python build_v40.py <v39.html> <v40.html>
"""
import json
import sys
from pathlib import Path

from build_v36 import find_data, replace_once

AF_SHIFT = (28.33, 0.35)            # the v35 hall shift (model4d.HALL_SHIFT)
STAIR_H = 9.3           # m, stair tower walls of 1-EC01-01 on the survey of 16.11
WALL_INSET = 0.35       # m, the tower's outer face inside the line of the long wall
KEEP_CAMPUS = ["water"]                        # no trees on the construction site view (user, 20.11)
TREE_KEYS = ["tree", "trunk", "bush", "hedge", "crown", "shrub"]

CSS = """
#modeseg{display:flex;gap:2px;background:var(--pan3);border:1px solid var(--line2);border-radius:8px;padding:2px;margin-bottom:4px}
#modeseg button{flex:1;padding:5px 0;border-radius:6px;font-weight:600;font-size:12px;color:var(--tx2);white-space:nowrap}
#modeseg button[aria-pressed="true"]{background:var(--amber);color:#1b1f24}
#factbtn{display:none!important}
"""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src, out = sys.argv[1], sys.argv[2]
    h = Path(src).read_text(encoding="utf-8")
    s, e = find_data(h)
    D = json.loads(h[s:e])
    moved = []
    for st in D["stage2"]:
        if st[0] in ("2-AF03", "2-AF04"):
            st[1] = round(st[1] + AF_SHIFT[0], 2)
            st[2] = round(st[2] + AF_SHIFT[1], 2)
            moved.append((st[0], st[1], st[2]))
    h = h[:s] + json.dumps(D, ensure_ascii=False, separators=(",", ":")) + h[e:]

    # segmented switch in the timeline panel
    h = replace_once(h, '<div class="rng" id="rangeLbl">',
                     '<div id="modeseg" role="group" aria-label="Режим ползунка">'
                     '<button id="modePlan" aria-pressed="true" title="Модель по плану ГПР">План</button>'
                     '<button id="modeFact" aria-pressed="false" title="Модель по факту съёмок, после последней съёмки — прогноз">Факт</button></div>'
                     '\n        <div class="rng" id="rangeLbl">')
    h = replace_once(h, "#dock .play svg{width:16px;height:16px}", "#dock .play svg{width:16px;height:16px}" + CSS)
    h = replace_once(h, "function setFact(on, key){ S.fact = on; $('factbtn').setAttribute('aria-pressed', on);",
                     "function setFact(on, key){ S.fact = on; $('factbtn').setAttribute('aria-pressed', on); "
                     "$('modePlan').setAttribute('aria-pressed', !on); $('modeFact').setAttribute('aria-pressed', on);")
    h = replace_once(h, "$('factbtn').addEventListener('click', () => setFact(!S.fact));",
                     "$('factbtn').addEventListener('click', () => setFact(!S.fact));\n"
                     "$('modePlan').addEventListener('click', () => { if (S.fact) setFact(false); });\n"
                     "$('modeFact').addEventListener('click', () => { if (!S.fact) setFact(true); });")
    # only our data centre on the site view
    h = replace_once(h, "const siteOn = p => p.site === 'campus' ? p.hideIn !== S.site : p.site === S.site;",
                     f"const KEEP_CAMPUS = new Set({json.dumps(KEEP_CAMPUS)}), TREES = new Set({json.dumps(TREE_KEYS)});\n"
                     "const siteOn = p => p.site === 'campus' ? (p.hideIn !== S.site && (S.site === 'campus' || KEEP_CAMPUS.has(p.key)))"
                     " : (p.site === S.site && !(S.site === 'kt' && (p.layer === 'ext' || TREES.has(p.key))));")
    # Stair towers as built (survey 16.11, 1-EC01-01, stairs4d / height profiles): walls 9.3 m high from the line of
    # the long wall (v 81.9) to v 89.6 - the model's block is 6.5 m high and starts 2.5 m inside the wall.
    # The block is taken to the nearest long wall of its building and raised to the measured height, in every EC.
    h = replace_once(h, "/* ---------------- обновление сцены ---------------- */",
                     "/* лестничные башни ЭЦ по съёмке 16.11: до линии продольной стены и высотой " + str(STAIR_H) + " м */\n"
                     "PARTS.filter(p => p.key === 'stair' && /^1-EC/.test(p.o.id)).forEach(p => {\n"
                     "  const bb = (p.geom.computeBoundingBox(), p.geom.boundingBox), d0 = bb.max.z - bb.min.z, h0 = bb.max.y - bb.min.y;\n"
                     "  p.items.forEach(it => {\n"
                     "    const v = -it.z, half = d0 * (it.sz ?? 1) / 2, lo = v - half, hi = v + half;\n"
                     "    const w1 = p.o.v0, w2 = p.o.v0 + p.o.W;                     // long walls of the building\n"
                     f"    let a = lo, b = hi; if (Math.abs(lo - w1) < Math.abs(hi - w2)) a = w1 + {WALL_INSET}; else b = w2 - {WALL_INSET};\n"
                     "    it.z = -(a + b) / 2; it.sz = (b - a) / d0; it.sy = " + str(STAIR_H) + " / h0;\n"
                     "  });\n"
                     "  p.fs = p.fg = -1;\n"
                     "});\n"
                     "/* ---------------- обновление сцены ---------------- */")
    Path(out).write_text(h, encoding="utf-8", newline="")
    print("stage II halls moved:", moved)
    print("written", out)


if __name__ == "__main__":
    main()
