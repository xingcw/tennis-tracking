"""Self-contained HTML session report (in the spirit of the session summaries of commercial
tennis apps): headline tiles, a bounce-placement court map, shot speed over the session and
a shot table. Everything is drawn in inline SVG by a small script; no network needed.

    python -m tennistrack dashboard out/report.json --out out/dashboard.html --side-names Left,Right
"""
from __future__ import annotations

import json
from pathlib import Path

from .court import DOUBLES_HALF_WIDTH, HALF_LENGTH, SERVICE_LINE, SINGLES_HALF_WIDTH


def _rallies(shots, gap_s=3.5):
    out, cur = [], []
    for sh in shots:
        if cur and sh["t_start"] - cur[-1]["t_start"] > gap_s:
            out.append(cur)
            cur = []
        cur.append(sh)
    if cur:
        out.append(cur)
    return out


def build(report_path, out_path, side_names=("Near", "Far"), title="Tennis session", video=None, poster=None):
    rep = json.loads(Path(report_path).read_text())
    shots = [s for s in rep["shots"] if s.get("plausible", True)]
    rallies = _rallies(shots)
    rows = []
    for ri, r in enumerate(rallies):
        for k, s in enumerate(r):
            b = s["bounces"][0] if s["bounces"] else None
            rows.append({
                "t": round(s["t_start"], 2), "rally": ri + 1, "n": k + 1, "side": s["hitter"],
                "speed": round(s["speed_kmh"], 1), "sigma": round(s.get("speed_sigma_kmh") or 0, 1),
                "how": s["start"], "net": None if s.get("net_clearance_m") is None else round(s["net_clearance_m"], 2),
                "bx": None if b is None else round(b["x"], 2), "by": None if b is None else round(b["y"], 2),
                "call": None if b is None else b["call"], "margin": None if b is None else round(b["margin_m"], 2),
                "conf": None if b is None else b.get("confidence"),
            })
    data = {
        "title": title, "names": {"near": side_names[0], "far": side_names[1]},
        "duration": rep["n_frames"] * rep["timestamps"]["period_s"] if isinstance(rep.get("timestamps"), dict) else None,
        "rallies": [len(r) for r in rallies], "shots": rows,
        "court": {"L": HALF_LENGTH, "D": DOUBLES_HALF_WIDTH, "S": SINGLES_HALF_WIDTH, "SL": SERVICE_LINE},
    }
    hero = ""
    if video:
        hero = (f'<div class="card hero"><video id="vid" src="{video}"'
                + (f' poster="{poster}"' if poster else "")
                + ' controls playsinline preload="metadata"></video>'
                '<div class="note" style="margin:10px 0 0">Click any dot or table row below to jump the video to that shot.</div></div>')
    html = (TEMPLATE.replace("/*DATA*/null", json.dumps(data)).replace("{{TITLE}}", title)
            .replace("<!--HERO-->", hero))
    Path(out_path).write_text(html, encoding="utf-8")
    return out_path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{TITLE}}</title>
<meta name="claude:search" content="A tennis session report built from one phone video: an annotated match video with ball trails, shot speeds and in/out calls, followed by charts of where each shot landed, shot speed over time, rally lengths and bounce depth for two players, plus a table of every shot. Similar to the session summaries of tennis tracking apps.">
<style>
.viz-root{color-scheme:light;--page:#f9f9f9;--surface-1:#ffffff;--text-primary:#191919;--text-secondary:#666666;
 --grid:#e7e7e7;--axis:#c2c2c2;--border:rgba(11,11,11,.10);--near:#257de0;--far:#f47230;
 --court:#2c5d8f;--court-out:#3f7a4f;--line:#f4f4f4;--good:#0aac23;--critical:#dc3c3d}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;--page:#0b0b0b;
 --surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
 --border:rgba(255,255,255,.10);--near:#338ced;--far:#e76624;--court:#24496f;--court-out:#2f5a3b;--line:#d8d8d8}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--page:#0b0b0b;--surface-1:#191919;--text-primary:#efefef;
 --text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--near:#338ced;--far:#e76624;
 --court:#24496f;--court-out:#2f5a3b;--line:#d8d8d8}
*{box-sizing:border-box}
body{margin:0}
.viz-root{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--page);color:var(--text-primary);
 min-height:100vh;padding:28px 32px 48px}
h1{font-size:22px;font-weight:600;margin:0 0 4px}
.sub{color:var(--text-secondary);font-size:13px;margin-bottom:20px}
.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:16px}
.tile,.card{background:var(--surface-1);border:1px solid var(--border);border-radius:12px}
.tile{padding:14px 16px}
.tile .k{font-size:12px;color:var(--text-secondary);display:flex;align-items:center;gap:6px}
.tile .v{font-size:28px;font-weight:600;margin-top:4px}
.tile .v small{font-size:14px;font-weight:500;color:var(--text-secondary);margin-left:2px}
.dot{width:10px;height:10px;border-radius:50%;display:inline-block}
.grid2{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:16px;margin-bottom:16px}
@media (max-width:900px){.grid2{grid-template-columns:1fr}}
.card{padding:16px 18px}
.card h2{font-size:15px;font-weight:600;margin:0 0 2px}
.card .note{font-size:12px;color:var(--text-secondary);margin-bottom:10px}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;color:var(--text-secondary);margin:6px 0 4px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.filters{display:flex;gap:6px;margin-bottom:16px;flex-wrap:wrap}
.filters button{font:inherit;font-size:13px;padding:6px 12px;border-radius:999px;border:1px solid var(--border);
 background:var(--surface-1);color:var(--text-primary);cursor:pointer}
.filters button[aria-pressed="true"]{background:var(--text-primary);color:var(--surface-1)}
svg text{font-family:inherit}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);border:1px solid var(--border);
 border-radius:8px;padding:8px 10px;font-size:12px;line-height:1.45;box-shadow:0 4px 16px rgba(0,0,0,.18);display:none;z-index:9}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th{text-align:left;font-weight:500;color:var(--text-secondary);border-bottom:1px solid var(--axis);padding:6px 8px}
td{border-bottom:1px solid var(--grid);padding:6px 8px}
td.num,th.num{text-align:right}
.status{display:inline-flex;align-items:center;gap:4px}
details summary{cursor:pointer;font-weight:600;font-size:15px}
.hero{margin-bottom:16px;padding:10px}.hero video{width:100%;display:block;border-radius:8px;background:#000;max-height:72vh}
.foot{font-size:12px;color:var(--text-secondary);margin-top:18px;max-width:900px;line-height:1.6}
#tbl tr[data-i]{cursor:pointer}#tbl tr[data-i]:hover td{background:var(--grid)}
</style></head>
<body><div class="viz-root">
<h1 id="title"></h1><div class="sub" id="sub"></div>
<!--HERO-->
<div class="filters" id="filters"></div>
<div class="tiles" id="tiles"></div>
<div class="grid2">
 <div class="card"><h2>Where the ball landed</h2>
  <div class="note">First bounce of every tracked shot. Filled = in, ring = out. Bounces on the far half of the camera are less certain.</div>
  <div class="legend" id="lg1"></div><svg id="court" role="img" aria-label="Bounce placement map"></svg></div>
 <div class="card"><h2>Shot speed through the session</h2>
  <div class="note">Speed off the racket (km/h). Hollow = contact point estimated from the baseline, not the hit sound.</div>
  <div class="legend" id="lg2"></div><svg id="speed" role="img" aria-label="Shot speed over time"></svg></div>
</div>
<div class="grid2">
 <div class="card"><h2>Rally length</h2><div class="note">Tracked shots per rally.</div><svg id="rally" role="img" aria-label="Rally lengths"></svg></div>
 <div class="card"><h2>Depth</h2><div class="note">Where first bounces land, measured from the net, by player.</div><svg id="depth" role="img" aria-label="Bounce depth"></svg></div>
</div>
<div class="card"><details><summary>All shots (table)</summary><div style="overflow:auto;margin-top:10px"><table id="tbl"></table></div></details></div>
<div class="foot">How this was made: one phone on a tripod, no sensors. The ball is found in every frame by a neural network, its flight is fitted in 3-D with gravity, air drag and spin, and speeds are given at the racket (from the hit sound when it is heard, otherwise extrapolated to the baseline). Expect a few km/h of error, more on the half of the court far from the camera. Shots the fit could not explain are left out.</div>
<div id="tip"></div>
</div>
<script>
const D=/*DATA*/null;
const NS="http://www.w3.org/2000/svg";
const $=id=>document.getElementById(id);
const css=v=>getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(v).trim();
const el=(tag,attrs,parent)=>{const e=document.createElementNS(NS,tag);for(const k in attrs)e.setAttribute(k,attrs[k]);if(parent)parent.appendChild(e);return e};
const HOW={hit:"seen at contact",hit_inferred:"from hit sound",hit_extrapolated:"extrapolated to baseline",first_seen:"first seen"};
const fmtT=t=>`${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,"0")}`;
let side="all";
const tip=$("tip");
function showTip(ev,html){tip.innerHTML=html;tip.style.display="block";const x=Math.min(ev.clientX+14,innerWidth-230);tip.style.left=x+"px";tip.style.top=(ev.clientY+14)+"px"}
function hideTip(){tip.style.display="none"}
function shotTip(s){return `<b>${D.names[s.side]}</b> · rally ${s.rally}, shot ${s.n} · ${fmtT(s.t)}<br>`+
 `${s.speed.toFixed(0)} km/h ±${s.sigma.toFixed(0)} (${HOW[s.how]})`+(s.net!=null?`<br>net clearance ${(s.net*100).toFixed(0)} cm`:"")+
 (s.call?`<br>bounce ${s.call} · ${(Math.abs(s.margin)*100).toFixed(0)} cm ${s.call=="IN"?"inside":"outside"} the line`:"")}
function legend(id,extra){const l=$(id);l.innerHTML="";for(const k of ["near","far"])l.insertAdjacentHTML("beforeend",`<span><i class="dot" style="background:var(--${k})"></i>${D.names[k]}</span>`);if(extra)l.insertAdjacentHTML("beforeend",extra)}
function seek(s){const v=$("vid");if(!v)return;v.currentTime=Math.max(0,s.t-1.2);const p=v.play();if(p)p.catch(()=>{});v.scrollIntoView({behavior:"smooth",block:"center"})}
const sel=()=>D.shots.filter(s=>side=="all"||s.side==side);
const med=a=>{if(!a.length)return null;const b=[...a].sort((x,y)=>x-y),m=b.length>>1;return b.length%2?b[m]:(b[m-1]+b[m])/2};

function filters(){const f=$("filters");f.innerHTML="";for(const [k,lab] of [["all","Both players"],["near",D.names.near],["far",D.names.far]]){
 const b=document.createElement("button");b.textContent=lab;b.setAttribute("aria-pressed",side==k);b.onclick=()=>{side=k;render()};f.appendChild(b)}}

function tiles(){const t=$("tiles");t.innerHTML="";const S=sel();
 const add=(k,v,unit,dot)=>t.insertAdjacentHTML("beforeend",`<div class="tile"><div class="k">${dot?`<i class="dot" style="background:var(--${dot})"></i>`:""}${k}</div><div class="v">${v}<small>${unit||""}</small></div></div>`);
 add("Shots tracked",S.length);add("Rallies",D.rallies.length);add("Longest rally",Math.max(...D.rallies),"shots");
 for(const k of ["near","far"]){if(side!="all"&&side!=k)continue;const sp=D.shots.filter(s=>s.side==k&&s.how!="first_seen").map(s=>s.speed);
  add(`${D.names[k]} median speed`,sp.length?med(sp).toFixed(0):"–","km/h",k);add(`${D.names[k]} top speed`,sp.length?Math.max(...sp).toFixed(0):"–","km/h",k)}
 const b=S.filter(s=>s.call);add("Bounces in",b.length?Math.round(100*b.filter(s=>s.call=="IN").length/b.length):"–","%")}

function court(){const svg=$("court");svg.innerHTML="";const C=D.court,pad=1.6;
 const W=2*(C.L+pad),H=2*(C.D+pad),sc=40;svg.setAttribute("viewBox",`0 0 ${W*sc} ${H*sc}`);svg.style.width="100%";
 const X=y=>(y+C.L+pad)*sc,Y=x=>(x+C.D+pad)*sc;
 el("rect",{x:0,y:0,width:W*sc,height:H*sc,rx:10,fill:css("--court-out")},svg);
 el("rect",{x:X(-C.L),y:Y(-C.D),width:2*C.L*sc,height:2*C.D*sc,fill:css("--court")},svg);
 const ln=(x0,y0,x1,y1,w)=>el("line",{x1:X(y0),y1:Y(x0),x2:X(y1),y2:Y(x1),stroke:css("--line"),"stroke-width":w||2},svg);
 ln(-C.D,-C.L,-C.D,C.L);ln(C.D,-C.L,C.D,C.L);ln(-C.S,-C.L,-C.S,C.L);ln(C.S,-C.L,C.S,C.L);
 ln(-C.D,-C.L,C.D,-C.L);ln(-C.D,C.L,C.D,C.L);ln(-C.S,-C.SL,C.S,-C.SL);ln(-C.S,C.SL,C.S,C.SL);ln(0,-C.SL,0,C.SL);
 ln(-C.D-.9,0,C.D+.9,0,4);
 const lab=(y,txt)=>el("text",{x:X(y),y:Y(-C.D-pad/2)+5,"text-anchor":"middle","font-size":24,fill:"#ffffff","fill-opacity":.9},svg).textContent=txt;
 lab(-C.L/2,`${D.names.near}'s half`);lab(C.L/2,`${D.names.far}'s half`);
 for(const s of sel()){if(s.bx==null)continue;const c=css("--"+s.side),cx=X(s.by),cy=Y(s.bx);
  const g=el("g",{},svg);el("circle",{cx,cy,r:16,fill:"transparent"},g);
  if(s.call=="IN")el("circle",{cx,cy,r:7,fill:c,stroke:css("--court"),"stroke-width":2},g);
  else el("circle",{cx,cy,r:6,fill:"none",stroke:c,"stroke-width":3},g);
  g.addEventListener("mousemove",e=>showTip(e,shotTip(s)));g.addEventListener("mouseleave",hideTip);g.style.cursor="pointer";g.addEventListener("click",()=>seek(s))}
 legend("lg1",`<span><svg width="12" height="12"><circle cx="6" cy="6" r="4" fill="none" stroke="currentColor" stroke-width="2"/></svg>out</span>`)}

function axes(svg,W,H,m,x0,x1,y0,y1,xt,yt,xf,yf){const X=v=>m.l+(v-x0)/(x1-x0)*(W-m.l-m.r),Y=v=>H-m.b-(v-y0)/(y1-y0)*(H-m.t-m.b);
 for(const v of yt){el("line",{x1:m.l,x2:W-m.r,y1:Y(v),y2:Y(v),stroke:css("--grid")},svg);
  el("text",{x:m.l-8,y:Y(v)+4,"text-anchor":"end","font-size":12,fill:css("--text-secondary")},svg).textContent=yf(v)}
 el("line",{x1:m.l,x2:W-m.r,y1:H-m.b,y2:H-m.b,stroke:css("--axis")},svg);
 for(const v of xt)el("text",{x:X(v),y:H-m.b+18,"text-anchor":"middle","font-size":12,fill:css("--text-secondary")},svg).textContent=xf(v);
 return [X,Y]}
const ticks=(a,b,n)=>{const st=[1,2,5,10,20,25,50,100,200].map(x=>x).find(s=>(b-a)/s<=n)||Math.ceil((b-a)/n);const o=[];for(let v=Math.ceil(a/st)*st;v<=b+1e-9;v+=st)o.push(v);return o};

function speed(){const svg=$("speed");svg.innerHTML="";const W=560,H=300,m={l:44,r:14,t:12,b:28};svg.setAttribute("viewBox",`0 0 ${W} ${H}`);svg.style.width="100%";
 const S=sel().filter(s=>s.how!="first_seen");const T=D.duration||Math.max(...D.shots.map(s=>s.t));const ymax=Math.max(120,...S.map(s=>s.speed+10));
 const [X,Y]=axes(svg,W,H,m,0,T,0,ymax,ticks(0,T,6),ticks(0,ymax,5),fmtT,v=>v);
 for(const s of S){const c=css("--"+s.side),g=el("g",{},svg);el("circle",{cx:X(s.t),cy:Y(s.speed),r:12,fill:"transparent"},g);
  if(s.how=="hit_extrapolated")el("circle",{cx:X(s.t),cy:Y(s.speed),r:4.5,fill:css("--surface-1"),stroke:c,"stroke-width":2.5},g);
  else el("circle",{cx:X(s.t),cy:Y(s.speed),r:5,fill:c,stroke:css("--surface-1"),"stroke-width":2},g);
  g.addEventListener("mousemove",e=>showTip(e,shotTip(s)));g.addEventListener("mouseleave",hideTip);g.style.cursor="pointer";g.addEventListener("click",()=>seek(s))}
 legend("lg2")}

function rally(){const svg=$("rally");svg.innerHTML="";const W=560,H=220,m={l:36,r:10,t:10,b:28};svg.setAttribute("viewBox",`0 0 ${W} ${H}`);svg.style.width="100%";
 const R=D.rallies,ymax=Math.max(...R)+1;const [X,Y]=axes(svg,W,H,m,0,R.length,0,ymax,[],ticks(0,ymax,4),v=>v,v=>v);
 const bw=(W-m.l-m.r)/R.length;R.forEach((n,i)=>{const x=X(i)+1,w=Math.max(2,bw-2),y=Y(n),h=Y(0)-y;
  const p=el("path",{d:`M${x},${Y(0)}V${y+Math.min(4,h)}q0,-4 4,-4h${w-8}q4,0 4,4V${Y(0)}Z`,fill:css("--text-secondary"),"fill-opacity":.55},svg);
  const hit=el("rect",{x:X(i),y:m.t,width:bw,height:H-m.t-m.b,fill:"transparent"},svg);
  hit.addEventListener("mousemove",e=>{p.setAttribute("fill-opacity",.9);showTip(e,`Rally ${i+1}: ${n} tracked shot${n>1?"s":""}`)});
  hit.addEventListener("mouseleave",()=>{p.setAttribute("fill-opacity",.55);hideTip()})});
 el("text",{x:(W+m.l)/2,y:H-6,"text-anchor":"middle","font-size":12,fill:css("--text-secondary")},svg).textContent="rallies in order"}

function depth(){const svg=$("depth");svg.innerHTML="";const W=560,H=220,m={l:90,r:14,t:10,b:30};svg.setAttribute("viewBox",`0 0 ${W} ${H}`);svg.style.width="100%";
 const L=D.court.L;const [X,Y]=axes(svg,W,H,m,0,L+1.5,0,2,[0,3,6.4,9,L],[],v=>v==6.4?"service line":v==L?"baseline":v==0?"net":v+" m",v=>"");
 for(const x of [D.court.SL,L])el("line",{x1:X(x),x2:X(x),y1:m.t,y2:H-m.b,stroke:css("--axis"),"stroke-dasharray":"3 3"},svg);
 ["near","far"].forEach((k,i)=>{if(side!="all"&&side!=k)return;const yc=m.t+(i+.5)*(H-m.t-m.b)/2;
  el("text",{x:m.l-10,y:yc+4,"text-anchor":"end","font-size":13,fill:css("--text-primary")},svg).textContent=D.names[k];
  D.shots.filter(s=>s.side==k&&s.by!=null).forEach((s,j)=>{const d=Math.abs(s.by),jit=((j*37)%13-6)*2.2,c=css("--"+k),g=el("g",{},svg);
   el("circle",{cx:X(Math.min(d,L+1.4)),cy:yc+jit,r:10,fill:"transparent"},g);
   if(s.call=="IN")el("circle",{cx:X(Math.min(d,L+1.4)),cy:yc+jit,r:5,fill:c,stroke:css("--surface-1"),"stroke-width":2},g);
   else el("circle",{cx:X(Math.min(d,L+1.4)),cy:yc+jit,r:4.5,fill:"none",stroke:c,"stroke-width":2.5},g);
   g.addEventListener("mousemove",e=>showTip(e,shotTip(s)));g.addEventListener("mouseleave",hideTip);g.style.cursor="pointer";g.addEventListener("click",()=>seek(s))})})}

function table(){const t=$("tbl");t.innerHTML=`<tr><th>Time</th><th class="num">Rally</th><th>Player</th><th class="num">Speed (km/h)</th><th>Contact</th><th class="num">Net clearance</th><th>Bounce</th><th class="num">Margin</th></tr>`;
 const L=sel();L.forEach((s,i)=>t.insertAdjacentHTML("beforeend",`<tr data-i="${i}"><td>${fmtT(s.t)}</td><td class="num">${s.rally}.${s.n}</td><td><span class="status"><i class="dot" style="background:var(--${s.side})"></i>${D.names[s.side]}</span></td>`+
  `<td class="num">${s.speed.toFixed(0)} ±${s.sigma.toFixed(0)}</td><td>${HOW[s.how]}</td><td class="num">${s.net==null?"–":(s.net*100).toFixed(0)+" cm"}</td>`+
  `<td>${s.call?`<span class="status"><span style="color:var(--${s.call=="IN"?"good":"critical"})">${s.call=="IN"?"✓":"✕"}</span>${s.call}</span>`:"–"}</td><td class="num">${s.margin==null?"–":(Math.abs(s.margin)*100).toFixed(0)+" cm"}</td></tr>`));
 t.onclick=e=>{const r=e.target.closest("tr[data-i]");if(r)seek(L[+r.dataset.i])}}

function render(){filters();tiles();court();speed();rally();depth();table()}
$("title").textContent=D.title;
$("sub").textContent=`${D.shots.length} tracked shots · ${D.rallies.length} rallies · ${D.duration?fmtT(D.duration):""} of video`;
render();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change",render);
</script></body></html>
"""
