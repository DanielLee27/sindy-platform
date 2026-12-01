"""Regenerate frontend/src/landing/benchmarkData.ts from results/runs.sqlite.

The front page shows real recorded runs as a systems x models grid. Run from
the project root after new comparison runs:

    .venv\Scripts\python scripts/gen_landing_benchmarks.py

The run store is opened read-only.
"""
import datetime
import sqlite3, json, collections, sys
c = sqlite3.connect("file:results/runs.sqlite?mode=ro", uri=True)
rows = c.execute("select system, model_name, family, spec_json, term_f1, reconstruction_error, batch_id, created_at from runs where status='ok'").fetchall()
agg = collections.defaultdict(lambda: {"f1": [], "acc": []})
fam = {}
for sysn, m, f, spec, f1, rec, b, t in rows:
    noise = json.loads(spec)["noise"]
    fam[m] = f
    a = agg[(sysn, m, noise)]
    if f1 is not None: a["f1"].append(f1)
    if rec is not None: a["acc"].append(max(0.0, 1.0 - rec))
    a.setdefault("n", 0); a["n"] += 1
mean = lambda xs: round(sum(xs)/len(xs), 3) if xs else None
bench = []
for (s, m, nz) in sorted(agg):
    a = agg[(s, m, nz)]
    bench.append((s, m, nz, a["n"], mean(a["f1"]), mean(a["acc"])))
    print(s, m, nz, a["n"], mean(a["f1"]), mean(a["acc"]), file=sys.stderr)
tot = c.execute("select count(*), count(distinct system), count(distinct model_name), count(distinct batch_id), substr(min(created_at),1,10), substr(max(created_at),1,10) from runs where status='ok'").fetchone()
blurbs = {
 "PySR": "Evolves equations by trial and error, free to combine any building blocks it likes.",
 "SINDy-poly": "Picks the fewest terms from a fixed menu of polynomials (x, y, x², xy, ...).",
 "SINDy-trig": "Picks the fewest terms from a fixed menu of sines and cosines.",
 "SINDy-poly+trig": "Picks the fewest terms from a combined menu of polynomials and sines/cosines.",
}
order = ["SINDy-poly", "SINDy-trig", "SINDy-poly+trig", "PySR"]
f = lambda v: "null" if v is None else repr(v)
out = []
out.append(f"// Generated from results/runs.sqlite on {datetime.date.today()}: {tot[0]} runs. Do not edit by hand; regenerate with a read-only")
out.append("// query: SELECT system, model_name, spec_json->noise, term_f1, reconstruction_error FROM runs WHERE status='ok',")
out.append("// grouped by (system, model_name, noise) and averaged over seeds/datasets. termF1 = mean(term_f1);")
out.append("// fitAccuracy = mean(max(0, 1 - reconstruction_error)). Numbers rounded to 3 decimals.")
out.append("")
out.append("export type ScoreKey = 'termF1' | 'fitAccuracy'")
out.append("")
out.append("export const SCORES: { key: ScoreKey; label: string; help: string; higherIsBetter: boolean; min: number; max: number }[] = [")
out.append("  {\n    key: 'termF1',\n    label: 'Right terms found',\n    help: 'How closely the discovered equation uses the same building blocks as the true one: 1 means exactly the right terms, nothing missing and nothing extra.',\n    higherIsBetter: true,\n    min: 0,\n    max: 1,\n  },")
out.append("  {\n    key: 'fitAccuracy',\n    label: 'How well the equations match the data',\n    help: 'How closely the discovered equations predict the rate of change at each measured point: 1 means a perfect match, 0 means no better than guessing zero.',\n    higherIsBetter: true,\n    min: 0,\n    max: 1,\n  },")
out.append("]")
out.append("")
out.append("export const MODELS: { name: string; family: string; blurb: string }[] = [")
for m in order:
    out.append(f"  {{ name: {json.dumps(m)}, family: {json.dumps(fam[m])}, blurb: {json.dumps(blurbs[m], ensure_ascii=False)} }},")
out.append("]")
out.append("")
out.append("export const BENCH: { system: string; model: string; noise: number; n: number; scores: Record<ScoreKey, number | null> }[] = [")
for s, m, nz, n, a, b in bench:
    out.append(f"  {{ system: {json.dumps(s)}, model: {json.dumps(m)}, noise: {nz}, n: {n}, scores: {{ termF1: {f(a)}, fitAccuracy: {f(b)} }} }},")
out.append("]")
out.append("")
out.append(f"export const TOTALS = {{ runs: {tot[0]}, systems: {tot[1]}, models: {tot[2]}, batches: {tot[3]}, firstRun: '{tot[4]}', lastRun: '{tot[5]}' }}")
open("frontend/src/landing/benchmarkData.ts", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
print(tot, file=sys.stderr)
