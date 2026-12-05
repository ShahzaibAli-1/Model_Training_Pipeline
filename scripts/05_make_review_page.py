"""Step 5 - build dataset/review/review.html, a local listening page for flagged clips.

Open it in a browser (double-click). For each clip: play cleaned/original audio,
Accept (optionally editing the transcript) or Reject. Progress is kept in the
browser; "Export decisions" downloads review_decisions.csv. Copy that file to
C:\\Data_Cleaning\\review_decisions.csv and re-run 04_build_dataset.py - accepted
clips move into train/validation/test, rejected ones are dropped.
"""
import csv, json, html
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "dataset" / "review"
rows = list(csv.DictReader(open(REV / "metadata.csv", encoding="utf-8")))
items = [dict(id=r["annotation_id"], a=r["file_name"], o=r["file_name_original"], label=r["brand_name"],
              text=r["transcription"], hyp=r["asr_hyp"], big=r["large_v3_hyp"], spk=r["speaker"], why=r["review_reason"],
              iss=r["audio_issues"], generic=r["generic_name"], form=r["dosage_form"]) for r in rows]
items.sort(key=lambda x: (x["spk"], x["label"].lower()))

page = """<!doctype html><html><head><meta charset="utf-8"><title>Clip Review</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--mut:#6b6b66;--line:#e2e2dc;--ok:#1f7a4d;--bad:#b3261e;--acc:#2f5bd3}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#20201f;--ink:#ecece8;--mut:#a3a39c;--line:#363633;--ok:#5cc28f;--bad:#f08a80;--acc:#8aa8ff}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 16px;display:flex;gap:12px;flex-wrap:wrap;align-items:center;z-index:2}
h1{font-size:17px;margin:0 12px 0 0}button,select{font:inherit;padding:5px 10px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
main{max-width:980px;margin:0 auto;padding:12px 16px 80px}
.c{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:10px 0;display:grid;gap:6px}
.c.accept{border-left:5px solid var(--ok)}.c.reject{border-left:5px solid var(--bad);opacity:.7}
.lab{font-size:18px;font-weight:600}.mut{color:var(--mut);font-size:13px}.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
input[type=text]{font:inherit;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--ink);min-width:240px;flex:1}
audio{height:32px;max-width:100%}.acc{color:var(--ok);border-color:var(--ok)}.rej{color:var(--bad);border-color:var(--bad)}
</style></head><body>
<header><h1>Flagged clip review</h1><span id="prog"></span>
<select id="f"><option value="">All speakers</option></select>
<select id="s"><option value="">All</option><option value="todo">Undecided</option><option value="accept">Accepted</option><option value="reject">Rejected</option></select>
<button id="exp">Export decisions</button><span class="mut">Keys: focus a card, A = accept, R = reject, Space = play</span></header>
<main id="m"></main>
<script>
const ITEMS=__DATA__;const KEY="medvoice_review_v1";let st={};try{st=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}};
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const f=document.getElementById("f"),s=document.getElementById("s"),m=document.getElementById("m");
[...new Set(ITEMS.map(i=>i.spk))].forEach(x=>f.insertAdjacentHTML("beforeend",`<option>${esc(x)}</option>`));
function render(){m.innerHTML="";ITEMS.forEach(it=>{const d=st[it.id]||{};if(f.value&&it.spk!==f.value)return;
 if(s.value==="todo"&&d.decision)return;if(s.value&&s.value!=="todo"&&d.decision!==s.value)return;
 const c=document.createElement("div");c.className="c "+(d.decision||"");c.tabIndex=0;
 c.innerHTML=`<div class="row"><span class="lab">${esc(it.label)}</span><span class="mut">${esc(it.generic)} · ${esc(it.form)} · ${esc(it.spk)}</span></div>
 <div class="mut">Whisper turbo heard: <b>${esc(it.hyp||"(nothing)")}</b> · large-v3 heard: <b>${esc(it.big||"(nothing)")}</b> · flagged: ${esc(it.why)} ${it.iss?"· audio: "+esc(it.iss):""}</div>
 <div class="row"><span class="mut">cleaned</span><audio controls preload="none" src="${esc(it.a)}"></audio><span class="mut">original</span><audio controls preload="none" src="${esc(it.o)}"></audio></div>
 <div class="row"><input type="text" value="${esc(d.text??it.text)}" aria-label="transcript"><button class="acc">Accept</button><button class="rej">Reject</button></div>`;
 const inp=c.querySelector("input"),au=c.querySelector("audio");
 const set=v=>{st[it.id]={decision:v,text:inp.value};save();c.className="c "+v;prog()};
 c.querySelector(".acc").onclick=()=>set("accept");c.querySelector(".rej").onclick=()=>set("reject");
 inp.onchange=()=>{if(st[it.id]){st[it.id].text=inp.value;save()}};
 c.onkeydown=e=>{if(e.target===inp)return;if(e.key==="a"){set("accept");c.nextElementSibling?.focus()}
  if(e.key==="r"){set("reject");c.nextElementSibling?.focus()}if(e.key===" "){e.preventDefault();au.paused?au.play():au.pause()}};
 m.appendChild(c)});prog()}
function prog(){const n=ITEMS.filter(i=>st[i.id]?.decision).length;document.getElementById("prog").textContent=`${n} / ${ITEMS.length} decided`}
f.onchange=render;s.onchange=render;
document.getElementById("exp").onclick=()=>{const q=v=>'"'+String(v).replace(/"/g,'""')+'"';
 const lines=["annotation_id,decision,text",...Object.entries(st).map(([k,v])=>[k,v.decision,q(v.text)].join(","))];
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([lines.join("\\n")],{type:"text/csv"}));a.download="review_decisions.csv";a.click()};
render();
</script></body></html>"""
(REV / "review.html").write_text(page.replace("__DATA__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
print("wrote", REV / "review.html", len(items), "items")
