"""Build dashboard/heat_stress_dashboard.html: one self-contained file that opens in Chrome, offline.

It wraps dashboard/page/index.html (the same page the online dashboard uses) with:
  - d3 v7 inlined (pass its path with --d3),
  - the CSV files from dashboard/data embedded as text,
  - a small stand-in for the online dashboard's `dash` object and colour tokens.

Usage:
  python src/build_standalone_dashboard.py --d3 path/to/d3.min.js
"""
import argparse, glob, json, os

TOKENS = """
:root { color-scheme: light dark; }
#dash-root {
  --color-fg: #1f1e1d; --color-fg-muted: #6b6a68; --color-bg: #faf9f5; --color-panel: #ffffff; --color-border-line: #e5e3dc;
  --color-ok: #2e7d4f; --color-warn: #a86a00; --color-bad: #b3261e;
  --font-anthropic-sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; --font-anthropic-serif: Georgia, "Times New Roman", serif;
  --cds-font-size-caption: 12px; --cds-font-size-body: 14px; --cds-font-size-heading: 18px; --cds-font-size-title: 28px; --cds-font-weight-medium: 600;
  --cds-gap-xs: 4px; --cds-gap-sm: 8px; --cds-gap-md: 14px; --cds-gap-lg: 20px; --cds-gap-xl: 32px; --cds-pad-lg: 16px; --cds-radius: 10px;
  --cds-chart-muted: #b9b6ad; --cds-chart-grid: #ecebe6; --cds-chart-axis: #b9b6ad; --cds-chart-reference: #8a877f; --cds-chart-status-critical: #b3261e;
  --cds-text-secondary: #6b6a68; --cds-surface-popover: #ffffff; --cds-border: #e5e3dc; --cds-shadow-popover: 0 4px 16px rgba(0,0,0,.12);
  --c1: #2f6fde; --c2: #d9822b; --c3: #3a9b6a; --c4: #8b5cf6; --c5: #c2416b;
  background: var(--color-bg); color: var(--color-fg); max-width: 1200px; margin: 0 auto; padding: 24px 20px 48px;
}
@media (prefers-color-scheme: dark) { #dash-root {
  --color-fg: #ecebe6; --color-fg-muted: #a3a19a; --color-bg: #1f1e1d; --color-panel: #2a2927; --color-border-line: #3b3a37;
  --cds-chart-muted: #6b6a68; --cds-chart-grid: #34332f; --cds-chart-axis: #6b6a68; --cds-text-secondary: #a3a19a;
  --cds-surface-popover: #2a2927; --cds-border: #3b3a37; --c1: #6c9cf0; --c2: #f0a35c; --c3: #5cc08d; --c4: #a98bfa; --c5: #e0708f; } }
html, body { margin: 0; background: #faf9f5; }
@media (prefers-color-scheme: dark) { html, body { background: #1f1e1d; } }
.hx-foot { font-size: 12px; color: var(--color-fg-muted); margin-top: 32px; }
"""

SHIM = r"""
(function () {
  const RAW = JSON.parse(document.getElementById('hx-data').textContent);
  const DATA = {};
  for (const [id, text] of Object.entries(RAW)) { const rows = d3.csvParse(text); DATA[id] = rows; }
  const calcs = {}, draws = [], onData = [];
  const res = (id) => {
    if (DATA[id]) return {status: 'ok', data: DATA[id], columns: DATA[id].columns};
    if (calcs[id]) { const c = calcs[id]; return {status: 'ok', data: c.fn(...c.inputs.map((i) => res(i).data))}; }
    return {status: 'missing', data: []};
  };
  const run = (d) => {
    document.querySelectorAll(`[data-draw="${d.name}"]`).forEach((el) => {
      try {
        if (typeof d.fn === 'function') d.fn(el);
        else { if (!el.__hxMade) { el.replaceChildren(); el.__hxMade = {v: d.fn.mount ? d.fn.mount(el) : null}; } if (d.fn.update) d.fn.update(el, el.__hxMade.v); }
      } catch (e) { console.error('draw', d.name, e); }
    });
  };
  window.dash = {
    data: res,
    calc: (id, spec) => { calcs[id] = spec; },
    loader: () => {},
    onData: (fn) => { onData.push(fn); fn(); },
    draw: (name, fn) => { if (fn === undefined) { draws.filter((d) => d.name === name).forEach(run); return; } const d = {name, fn}; draws.push(d); },
    colors: ['var(--c1)', 'var(--c2)', 'var(--c3)', 'var(--c4)', 'var(--c5)'],
    params: () => ({}), setParams: () => {}, resetParams: () => {}, setLink: () => {}, refresh: () => {},
  };
  window.__hxRunAll = () => { onData.forEach((f) => f()); draws.forEach(run); };
  let w = 0;
  window.addEventListener('resize', () => { const n = document.getElementById('dash-root').clientWidth; if (n !== w) { w = n; window.__hxRunAll(); } });
})();
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d3", required=True)
    ap.add_argument("--page", default="dashboard/page/index.html")
    ap.add_argument("--data", default="dashboard/data")
    ap.add_argument("--out", default="dashboard/heat_stress_dashboard.html")
    a = ap.parse_args()
    page = open(a.page, encoding="utf-8").read()
    page = "\n".join(l for l in page.split("\n") if not l.startswith('<meta name="dash-'))
    data = {os.path.basename(p)[:-4]: open(p, encoding="utf-8").read() for p in sorted(glob.glob(f"{a.data}/*.csv"))}
    d3js = open(a.d3, encoding="utf-8").read()
    blob = json.dumps(data).replace("</", "<\\/")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Heat-Stress Governance Dashboard</title>
<style>{TOKENS}</style>
<script>{d3js}</script>
<script type="application/json" id="hx-data">{blob}</script>
<script>{SHIM}</script>
</head><body><div id="dash-root">
{page}
<p class="hx-foot">Data: the project's exported runs of 8 December 2026 (NIST AI RMF and EU AI Act mappings), joined by src/crosswalk.py. This file works offline.</p>
</div>
<script>window.__hxRunAll();</script>
</body></html>
"""
    open(a.out, "w", encoding="utf-8").write(html)
    print("written", a.out, f"{len(html)/1024:.0f} KB")


if __name__ == "__main__":
    main()
