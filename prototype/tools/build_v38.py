"""v38 of the 4D page: the fact mode shows the real survey, not model elements.

Two timelines behind one button ("Факт и прогноз" on / off):
  План             - the schedule, model elements as before.
  Факт и прогноз   - up to the last survey: the real drone survey mesh of the latest survey on or before the date
                     (export_survey_meshes.py -> QTwin_4D_съёмки/<date>.js next to the page, loaded when needed);
                     nothing of the model is drawn over it, the page's own ground, roads and pads are hidden.
                     After the last survey: that survey's mesh plus, as model elements, only what the forecast
                     (v37: pace of each schedule row) adds between the last survey and the date.
                     The switch "План" in the settings draws the plan of the date as a translucent outline.
Built on top of v37 (python build_v37.py ...), which carries the fact estimate and the forecast.

Usage: python build_v38.py <v37.html> <v38.html>
"""
import re
import sys
from pathlib import Path

from build_v36 import replace_once

MESH_DIR = "QTwin_4D_съёмки"

JS = r"""
/* ---------------- реальная съёмка в режиме «по факту» (v38) ---------------- */
const MESH_DIR = '__MESH_DIR__';
const SURV = {};
const surveyKeyFor = t => t < SD[0] - DAY / 2 ? null : FX2.dates[Math.max(0, surveyIdx(Math.min(t, LASTT)))];
function b64buf(s){ const b = atob(s); const u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u.buffer; }
window.__qtwinSurvey = (date, d) => {
  const grp = new THREE.Group(); grp.visible = false; grp.userData.survey = date;
  d.parts.forEach(p => {
    const q = new Uint16Array(b64buf(p.pos)), uq = new Uint16Array(b64buf(p.uv)), idx = new Uint32Array(b64buf(p.idx));
    const pos = new Float32Array(q.length);
    for (let i = 0; i < q.length; i++) { const k = i % 3; pos[i] = p.lo[k] + q[i] / 65535 * (p.hi[k] - p.lo[k]); }
    const uv = new Float32Array(uq.length); for (let i = 0; i < uq.length; i++) uv[i] = uq[i] / 65535;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    g.setIndex(new THREE.BufferAttribute(idx, 1));
    const img = new Image(); const tex = new THREE.Texture(img);
    tex.flipY = false; tex.colorSpace = 'srgb';
    img.onload = () => { tex.needsUpdate = true; dirty = true; }; img.src = p.tex;
    const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({map: tex, side: THREE.DoubleSide}));
    m.frustumCulled = false; grp.add(m);
  });
  scene.add(grp); SURV[date] = {status: 'ok', grp}; dirty = true; if (S.fact) factHint();
};
function loadSurvey(date){
  if (SURV[date]) return;
  SURV[date] = {status: 'loading'};
  const sc = document.createElement('script'); sc.src = MESH_DIR + '/' + date + '.js';
  sc.onerror = () => { SURV[date].status = 'error'; if (S.fact) factHint(); };
  document.head.appendChild(sc);
}
const FACT_HIDDEN = new Map();
function applyFactScene(){
  const on = S.fact && S.site === 'kt';
  const key = on ? surveyKeyFor(S.t) : null;
  if (key) loadSurvey(key);
  Object.entries(SURV).forEach(([d, v]) => { if (v.grp) v.grp.visible = d === key; });
  if (on) {
    const keep = new Set();
    PARTS.forEach(p => { keep.add(p.solid); keep.add(p.ghost); keep.add(p.solid.parent); });
    Object.values(SURV).forEach(v => { if (v.grp) keep.add(v.grp); });
    scene.children.forEach(o => { if (o.isLight || keep.has(o)) return; if (!FACT_HIDDEN.has(o)) FACT_HIDDEN.set(o, o.visible); o.visible = false; });
  } else if (FACT_HIDDEN.size) { FACT_HIDDEN.forEach((v, o) => { o.visible = v; }); FACT_HIDDEN.clear(); }
}
"""

FRAC = """  frac(t, fact){
    if (fact && S.site === 'kt') {                    // факт: реальная съёмка; модель — только прогноз после неё
      const g0 = S.planGhost ? this.frac(t, false)[1] : 0;
      if (this.inv || this.always || t <= LASTT + DAY / 2) return [0, g0];
      const a = partFact(this, t), b = partFact(this, LASTT), N = this.N;
      let arr;
      if (a.arr && b.arr) arr = a.arr.map((v, i) => v && !b.arr[i] ? 1 : 0);
      else { arr = new Array(N).fill(0); for (let i = Math.round(b.share * N); i < Math.round(a.share * N); i++) arr[i] = 1; }
      const s = arr.reduce((x, v) => x + v, 0) / Math.max(1, N);
      return [s, Math.max(s, g0), arr];
    }
    if (this.always) return [1,1];"""

HINT = r"""function factHint(){
  const f1 = v => v.toFixed(1).replace('.', ',');
  const key = surveyKeyFor(S.t), st = key ? SURV[key] : null;
  const load = st && st.status === 'loading' ? ' · загружается…' : (st && st.status === 'error' ? ` · файл съёмки не найден (${MESH_DIR}/${key}.js рядом со страницей)` : '');
  let s;
  if (!key) s = `До первой съёмки (${fmt(SD[0])}) снимков нет`;
  else if (S.t <= LASTT + DAY / 2) {
    const j = FX2.dates.indexOf(key), er = FERR[j - 1];
    s = `Факт · реальная съёмка ${fmt(SD[j])}` + (S.factKey ? '' : ' (последняя до этой даты)') + load
      + (S.factKey && er ? ` · прогноз со съёмки ${fmt(SD[j - 1])} ошибся на ${f1(er.mae)} п.п.` : '');
  } else s = `Съёмка ${fmt(LASTT)} + прогноз по темпу: элементы модели — что достроят к ${fmt(S.t)}` + load
      + (FERR_MEAN != null ? ` · средняя ошибка прогноза ${f1(FERR_MEAN)} п.п.` : '');
  $('hint').textContent = s;
}"""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    src, out = sys.argv[1], sys.argv[2]
    h = Path(src).read_text(encoding="utf-8")
    h = replace_once(h, "/* по элементам: доказанное сканом показано всегда", JS.replace("__MESH_DIR__", MESH_DIR)
                     + "/* по элементам: доказанное сканом показано всегда")
    # v37's fact block in Part.frac -> the survey mode
    m = re.search(r"  frac\(t, fact\)\{\n    if \(this\.always\) return \[1,1\];\n    if \(fact\) \{.*?return cur\.arr \? \[cur\.share, g, cur\.arr\] : \[cur\.share, g\]; \}", h, re.S)
    if not m:
        raise SystemExit("v37 frac block not found")
    h = h[:m.start()] + FRAC + h[m.end():]
    m = re.search(r"function factHint\(\)\{\n.*?\n  \$\('hint'\)\.textContent = s;\n\}", h, re.S)
    if not m:
        raise SystemExit("factHint not found")
    h = h[:m.start()] + HINT + h[m.end():]
    h = replace_once(h, "if (dirty) updateScene();", "if (dirty) { updateScene(); applyFactScene(); }")
    h = replace_once(h, "title=\"Переключить: план по ГПР / факт по съёмкам и прогноз после",
                     "title=\"Переключить: план по ГПР / реальные съёмки с дрона и прогноз после")
    Path(out).write_text(h, encoding="utf-8", newline="")
    print("written", out)


if __name__ == "__main__":
    main()
