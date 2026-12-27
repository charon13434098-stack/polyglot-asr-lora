"""Standalone SVG and HTML diagnostics. Transcript text is always rendered as text."""

from __future__ import annotations

import json
from html import escape
from string import Template

from polyglot_asr.eval.error_analysis import BUCKETS, EDIT_TAGS, FLAGS, pct


def _bars(models, buckets=False):
    labels = BUCKETS if buckets else EDIT_TAGS + FLAGS
    series = [
        (
            i,
            j,
            model["buckets"][name]["mer"]
            if buckets
            else model["categories"][name]["rate"],
        )
        for i, name in enumerate(labels)
        for j, model in enumerate(models.values())
    ]
    peak = max((value or 0 for _, _, value in series), default=0) or 1
    svg = [
        f'<svg viewBox="0 0 420 {len(labels) * 36}" role="img" aria-label="Grouped rates">'
    ]
    for i, name in enumerate(labels):
        svg.append(f'<text x="0" y="{i * 36 + 20}">{name.replace("_", " ")}</text>')
    for i, j, value in series:
        y = i * 36 + j * 14
        width = 196 * (value or 0) / peak
        svg.append(
            f'<rect x="145" y="{y}" rx="3" width="{width}" height="12" class="m{j}"/>'
            f'<text x="{150 + width}" y="{y + 11}">{pct(value)}</text>'
        )
    return "".join(svg) + "</svg>"


def _scatter(rows):
    peak = max(1, max(max(r["A"]["mer"], r["B"]["mer"]) for r in rows))
    svg = [
        '<svg viewBox="0 0 420 215" role="img" aria-label="A vs B MER">',
        '<path d="M40 12V180H400 M40 180L400 12" fill="none" stroke="#8795a3"/>',
        f'<text x="0" y="12">{peak:.0%}</text><text x="365" y="198">{peak:.0%}</text>',
        '<text x="12" y="96">B</text><text x="210" y="201">A</text>',
    ]
    for row in rows:
        a, b = row["A"]["mer"], row["B"]["mer"]
        svg.append(
            f'<circle cx="{40 + 360 * a / peak}" cy="{180 - 168 * b / peak}" r="4" opacity=".6" '
            f'fill="{"#ca4840" if b > a else "#047968" if b < a else "#718192"}">'
            f"<title>{escape(str(row['id']))} · {pct(a)} → {pct(b)}</title></circle>"
        )
    return "".join(svg) + "</svg>"


def render_dashboard(report: dict) -> str:
    models, rows = report["models"], report["utterances"]
    summary = "".join(
        f'<strong class="m{i}">{label} · {pct(m["mer"])} MER</strong>'
        for i, (label, m) in enumerate(models.items())
    )
    stats = report.get("bootstrap")
    if stats:
        summary += (
            f"B − A {stats['diff_b_minus_a_pct']:+.2f} pp · "
            f"95% CI {stats['ci95_diff_pct']} pp · p = {stats['p_value']}"
        )
    for label, source in report.get("sources", {}).items():
        summary += f"<div><small>{label} · {escape(source)}</small></div>"
    charts = (
        "<section><h2>Error rates</h2>"
        + _bars(models)
        + "<small>Edits per reference token. Last four flags per utterance. Tags overlap.</small></section>"
        "<section><h2>MER by reference switches</h2>" + _bars(models, True)
    )
    if "B" in models:
        charts += (
            "<h2>Utterance MER · A vs B</h2>"
            + _scatter(rows)
            + "<small>Below diagonal = improved</small>"
        )
    else:
        charts += "<h2>Reference distribution</h2>" + "".join(
            f"<p>{name} switches · {data['samples']} utterances</p>"
            for name, data in models["A"]["buckets"].items()
        )
    browser_rows = [dict(row, id=str(row["id"])) for row in rows]
    payload = json.dumps(browser_rows, ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    return Template(_PAGE).substitute(
        summary=summary, charts=charts + "</section>", data=payload
    )


_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Polyglot ASR · Error analysis</title>
<style>
body{margin:auto;max-width:1100px;padding:3vw;font:15px/1.55 system-ui;color:#162940;background:#f3f6fa}
h1,h2{margin:0 0 12px;letter-spacing:-.03em}h2{font-size:18px}
strong{margin-right:20px}.m0{fill:#405cc6;color:#405cc6}.m1{fill:#008570;color:#007761}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,385px),1fr));gap:16px;margin:20px 0}
section{background:white;border:1px solid #dce3eb;border-radius:14px;padding:20px}
svg{display:block;width:100%;font:12px system-ui;fill:#374a62;margin-bottom:16px}
small{color:#52677a}nav{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0;align-items:center}
input,select,button{font:inherit;padding:6px 10px;border:1px solid #bfccda;background:white;border-radius:6px}
button:enabled{cursor:pointer;color:#3451b5}table{width:100%;border-collapse:collapse;text-align:left}
td,th{padding:12px 6px;border-top:1px solid #dde4ed;vertical-align:top;overflow-wrap:anywhere}
td:first-child{width:16%}del,ins{padding:1px 3px;border-radius:4px}
del{background:#ffe3e0;color:#9b221d}ins{background:#d1faea;color:#006443;text-decoration:none}
</style><body><h1>Code-switch diagnostics</h1>$summary<main>$charts</main>
<section><h2>Utterances</h2>
<small>Normalized alignment · <del>reference</del> <ins>hypothesis</ins> · hover edits for tags</small>
<nav><input id="query" type="search" placeholder="Search text or ID" aria-label="Search">
<select id="tag" aria-label="Error tag"><option value="">All tags</option></select>
<select id="bucket" aria-label="Switch count"><option value="">All switches</option>
<option>0</option><option>1–2</option><option>3+</option></select>
<select id="direction" aria-label="Change"><option value="">All changes</option>
<option>Improved</option><option>Regressed</option><option>Unchanged</option></select></nav>
<nav><button id="prev">Previous</button><span id="count" aria-live="polite"></span><button id="next">Next</button></nav>
<table><thead><tr><th>ID / switches</th><th>Reference &amp; alignments</th><th>MER</th></tr></thead><tbody></tbody></table>
</section><script type="application/json" id="rows">$data</script>
<script>
const by=id=>document.getElementById(id), data=JSON.parse(by('rows').textContent);
const labels=data[0].B?['A','B']:['A'], tags=new Set(), size=40;
by('direction').hidden=labels.length===1;
for(const r of data){
 r.tags=labels.flatMap(k=>[...Object.keys(r[k].counts),...r[k].flags]);
 r.tags.forEach(t=>tags.add(t));
 r.search=[r.id,r.reference,...labels.map(k=>r[k].hypothesis)].join(' ').toLowerCase();
 r.change=r.delta<0?'Improved':r.delta>0?'Regressed':'Unchanged';
}
[...tags].sort().forEach(t=>by('tag').add(new Option(t,t)));
function add(parent,tag,text){
 const el=document.createElement(tag);el.textContent=text;parent.append(el);return el;
}
let offset=0;
function draw(){
 const query=by('query').value.toLowerCase(),tag=by('tag').value,b=by('bucket').value,d=by('direction').value;
 const filtered=data.filter(r=>r.search.includes(query)&&(!tag||r.tags.includes(tag))&&(!b||r.bucket===b)&&(!d||r.change===d));
 if(d)filtered.sort((a,b)=>Math.abs(b.delta)-Math.abs(a.delta));
 const body=document.querySelector('tbody');body.replaceChildren();
 by('prev').disabled=offset===0;by('next').disabled=offset+size>=filtered.length;
 by('count').textContent=filtered.length?(offset+1)+'–'+Math.min(offset+size,filtered.length)+' of '+filtered.length:'No matches';
 for(const r of filtered.slice(offset,offset+size)){
  const tr=body.insertRow(),id=tr.insertCell(),cell=tr.insertCell(),score=tr.insertCell();
  add(id,'div',r.id);add(id,'small',r.switches+' switches');add(cell,'b',r.reference||'∅');
  for(const k of labels){
   const m=r[k],line=add(cell,'div',k+' · ');
   line.title=m.hypothesis;
   for(const e of m.alignment){
    if(e.op==='equal')line.append(e.ref);
    else {
     if(e.ref)add(line,'del',e.ref).title=e.tags.join(', ');
     if(e.hyp)add(line,'ins',e.hyp).title=e.tags.join(', ');
    }
    line.append(' ');
   }
   add(cell,'small',[...Object.keys(m.counts),...m.flags].join(' · '));
   add(score,'div',k+' '+(100*m.mer).toFixed(1)+'%');
  }
  if(r.B)add(score,'small','Δ '+(100*r.delta).toFixed(1)+' pp');
 }
}
for(const id of ['query','tag','bucket','direction'])by(id).oninput=()=>{offset=0;draw()};
by('prev').onclick=()=>{offset-=size;draw()};by('next').onclick=()=>{offset+=size;draw()};draw();
</script></body></html>"""
