"""Self-contained Chinese results browser. Run after extend_v2.py."""

import argparse
import csv
import json
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--smoke", action="store_true")
smoke = ap.parse_args().smoke
root = Path(__file__).resolve().parent / "outputs"
if smoke:
    root /= "smoke"


def rows(name):
    with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


obj = dict(
    smoke=smoke,
    real=rows("extended/comparison"),
    tasks=rows("extended/pool_sensitivity"),
    costs=rows("stage2/exp1_upstream_tasks"),
    paired=rows("extended/simA_paired_change"),
)
for key in ["A", "B"]:
    obj[key] = rows(f"stage3/sim{key}_contrasts")
    obj[key + "means"] = rows(f"stage3/sim{key}_summary")
page = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MinPI v2 · 实验结果</title>
<style>
:root{--ink:#122d3d;--dim:#495e6c;--hair:#d3dedf;--good:#006c6b;--bad:#ab4828}
*{box-sizing:border-box}
body{margin:0 auto;padding:36px clamp(16px,4vw,56px);max-width:1400px;background:#f5f7f7;color:var(--ink);font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;border-top:3px solid var(--ink);padding-top:12px}
h1{font:600 clamp(24px,3vw,35px) Georgia,"Microsoft YaHei",serif;margin:12px 0}
h2{font-size:19px;margin:0} p{margin:.5em 0;color:var(--dim)}
#status{font-weight:600;color:var(--good)}
.controls{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-end;padding:12px 0}
label{display:grid;gap:3px;font-size:13px;color:var(--dim)}
select{padding:8px;border-radius:4px;background:white;border:1px solid #a9b8bc;color:var(--ink);font:600 14px system-ui;max-width:100%}
select:focus-visible{outline:3px solid #21879b}
[hidden]{display:none!important}
#message{border-left:3px solid var(--good);padding:9px 16px;background:#e6efee;margin:10px 0 14px;color:var(--ink)}
section{margin:19px 0;padding:20px 24px;background:#fff;border:1px solid #e0e6e6;border-radius:6px}
.scroll{overflow:auto}
table{border-collapse:collapse;width:100%;min-width:850px;font-size:14px}
td,th{padding:7px 9px;text-align:right;white-space:nowrap;border-bottom:1px solid #e3e9e9}
td:first-child,th:first-child{text-align:left}
thead th{font-weight:500;font-size:13px;color:var(--dim);border-bottom:1px solid #849ba1}
tbody th{font-weight:500} tbody tr:hover{background:#edf3f5}
tr.anchor{background:#e8f2f1} tr.anchor th{font-weight:700}
td.best{font-weight:750;text-decoration:underline;text-underline-offset:4px}
.plot{width:24%;min-width:175px;padding:0 4px;text-align:center}
.axis{position:relative;height:31px;background:linear-gradient(to right,transparent 49.75%,#899ba2 49.75%,#899ba2 50.25%,transparent 50.25%)}
.axis span,.axis i{display:block;position:absolute;top:50%;background:currentColor}
.axis span{height:2px;margin-top:-1px}.axis i{width:8px;height:8px;border-radius:5px;transform:translate(-50%,-50%)}
details{margin-top:10px;color:var(--dim);font-size:14px}
small,footer{color:var(--dim);font-size:13px}summary{cursor:pointer}footer{border-top:1px solid var(--hair);padding:14px 0}
@media(max-width:710px){body{padding:15px}section{padding:12px}.controls{gap:9px}}
@media print{body{padding:0;font-size:12px}section{break-inside:avoid}table{min-width:0;font-size:10px}td,th{padding:3px}.plot{min-width:80px}.axis{height:20px}thead th{font-size:10px}}
</style></head><body>
<header><h1>MinPI <span style="font-weight:400">/</span> v2 实验结果</h1><div id="status"></div></header>
<div class="controls">
<label>实验<select id="view"><option value="real">真实任务</option><option value="A">仿真 A · 线性替代</option><option value="B">仿真 B · 非线性交互</option></select></label>
<label>部署指标<select id="metric"><option value="L">L · 锁定菜单</option><option value="Fixed">Fixed · 固定中点模型</option><option value="Rv">Rv · 外部重选</option></select></label>
<label class="real">任务集合<select id="pool"><option value="all">全部任务</option><option value="main">脚本主表 · 测试筛选</option><option value="validation_filter">验证筛选 · 敏感性分析</option></select></label>
<label class="real">分群<select id="regime"><option value="pc">PC1 协变量分群</option><option value="random">等规模随机分群</option></select></label>
<label class="real">预测器<select id="model"><option value="linear">Linear</option><option value="cart">CART</option><option value="lgbm">LightGBM</option></select></label>
<label class="sim">对照<select id="cmp"><option value="initial">Initial</option><option value="restricted">Restricted</option><option value="mean">Mean</option><option value="center">Center</option></select></label>
</div>
<div id="message"></div>
<p>损失及差值均以 10⁻³ 为单位，越低越好。差值为参照方法减去对照方法。区间整体落在零线左侧时支持参照方法，右侧时支持对照方法。横轴范围按表调整。</p>
<main id="content"></main>
<footer id="note"></footer>
<script>
const D=__INPUT__, $=id=>document.getElementById(id), val=id=>$(id).value;
const names={linear:'Linear',cart:'CART',lgbm:'LightGBM',segment:'Segment',joint:'Center',two_views:'Endpoints',coupled:'Box',shapley:'Shapley',banzhaf:'Banzhaf',robust_banzhaf:'Robust Banzhaf',minpi:'Threshold MinPI',min_delta:'Min. marginal',single:'Singleton',uniform:'Uniform',all:'All',initial:'Initial',restricted:'Restricted',mean:'Mean',center:'Center',banzhaf_tie:'Banzhaf tie-break'};
const fmt=x=>(Math.abs(x)<.0000005?'0.000':(1000*x).toFixed(3)).replace('-','−');
const col=(l,h)=>h<0?'var(--good)':l>0?'var(--bad)':'var(--dim)';
function plot(d,l,h,max){
 let pos=x=>50+47*x/max;
 return '<div class="axis" style="color:'+col(l,h)+'"><span style="left:'+pos(l)+'%;width:'+(pos(h)-pos(l))+'%"></span><i style="left:'+pos(d)+'%"></i></div>'
}
function tbl(title,info,headers,body){return '<section><h2>'+title+'</h2><p>'+info+'</p><div class="scroll"><table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+body+'</tbody></table></div></section>'}
const spread=rows=>Math.max(1e-7,...rows.flatMap(r=>[Math.abs(r.lo95??r.low),Math.abs(r.hi95??r.high),Math.abs(r.diff??r.delta)]));
const interval=(d,l,h,s)=>'<td>'+fmt(d)+'</td><td class="plot">'+plot(d,l,h,s)+'</td><td>['+fmt(l)+', '+fmt(h)+']</td>';
function realTable(part,rows){
 const a=rows.filter(r=>r.panel===part).sort((r,s)=>r.mean-s.mean), s=spread(a), t=names[a[0].reference];
 const desc=part==='joint'?'每个面板联合删除两个组。参照方法为 Segment。':'先指定一个组，再考虑另一组撤回时的最坏超额成本。参照方法为 All。';
 let body=a.map(r=>{
  let self=r.reference===r.method;
  return '<tr class="'+(self?'anchor':'')+'"><th>'+names[r.method]+'</th><td class="'+(r.mean-a[0].mean<1e-12?'best':'')+'">'+fmt(r.mean)+'</td><td>'+fmt(r.median)+'</td>'+(self?'<td>—</td><td class="plot"><div class="axis"></div></td><td>—</td><td>—</td>':interval(+r.diff,+r.lo95,+r.hi95,s)+'<td>'+[r.wins,r.ties,r.losses].join(' / ')+'</td>')+'</tr>';
 }).join('');
 return tbl(part==='joint'?'联合删除':'提前提名',desc,['方法','均值','中位数',t+' − 对照','配对差与零线','95% 区间',t+' 胜 / 平 / 负'],body);
}
function costBreakdown(tasks){
 const selected=new Set(tasks.map(t=>t.task_id));
 const metrics=['L','Delete','Choose','Fixed','Rv','Mid','Validation'], totals={};
 for(const r of D.costs)if(r.family===val('model') && r.regime===val('regime') && selected.has(r.task_id)){
  const sums=totals[r.rule]??=metrics.map(()=>0);
  metrics.forEach((k,i)=>sums[i]+=+r[k]/selected.size)
 }
 const body=Object.entries(totals).sort((a,b)=>a[1][0]-b[1][0]).map(([k,x])=>{
  if(Math.abs(x[0]-x[1]-x[2])>1e-10)throw Error('inconsistent locked loss');
  const pct=x[0]>1e-12?100*x[1]/x[0]:0;
  return '<tr class="'+(k==='segment'?'anchor':'')+'"><th>'+names[k]+'</th>'+x.slice(0,3).map(v=>'<td>'+fmt(v)+'</td>').join('')+'<td><div style="height:10px;background:linear-gradient(90deg,#006c6b '+pct+'%,#b3c3cd '+pct+'%)"></div></td>'+x.slice(3).map(v=>'<td>'+fmt(v)+'</td>').join('')+'</tr>'
 }).join('');
 return tbl('联合删除的损失分解','按所选任务、分群及模型汇总所有指标。锁定菜单的最坏损失 L 等于删除损失（深绿）与余下模型的选择损失（浅灰）之和。Mid 只评价等比例部署，Validation 为验证集风险。',['方法','L','删除','选择','占比','Fixed','Rv','Mid','Validation'],body)
}
function show(){
 const m=val('metric'), g=val('view'), c=val('cmp'), isReal=g==='real', isA=g==='A';
 document.querySelectorAll('label.real').forEach(e=>e.hidden=!isReal);
 document.querySelectorAll('label.sim').forEach(e=>e.hidden=isReal);
 if(isReal){
  const pool=val('pool'), data=D.real.filter(r=>r.metric===m&&r.pool===pool&&r.family===val('model')&&r.regime===val('regime'));
  const tasks=D.tasks.filter(r=>pool==='all'||r[pool==='main'?'admit_test':'admit_val']==='True');
  $('status').textContent=(D.smoke?'仅试跑 · ':'')+tasks.length+' 项任务 · '+(D.smoke?1:5)+' 轮 · '+names[val('model')];
  if(!data.length){$('message').textContent='该集合无任务';$('content').innerHTML='';return}
  $('message').innerHTML=(pool==='all'?'按任务等权汇总，包含小样本与低信号任务。':('入选条件为样本数至少 350，三种模型中最好的平均效用增益至少 0.02。'+(pool==='main'?'本表使用测试集筛选，请对照全部任务。':'本表改用验证集筛选。')))+'<details><summary>查看任务名单</summary>'+tasks.map(x=>x.task_id).join(' · ')+'</details>';
  $('content').innerHTML=realTable('joint',data)+realTable('nomination',data)+costBreakdown(tasks);
  $('note').textContent='先对每个任务的轮换取均值，再按任务配对重采样 50,000 次。此页统一显示逐项 95% 区间。表内下划线标示最低均值，底色标示参照方法。Linear 在分类上使用逻辑回归，在回归上使用岭回归。Fraud 在分折前按 1∶4 抽样。';
 }else{
  const a=D[g].filter(r=>r.metric===m&&r.left==='all'&&r.right===c),s=spread(a);
  const sel=(r,k)=>D[g+'means'].find(z=>z.family===r.family&&z.rho===r.rho&&z.metric===m&&z.method===k);
  $('status').textContent=(D.smoke?'仅试跑 · ':'')+a[0].n_seeds+' 个配对种子';
  const q=D.paired.find(x=>x.metric===m);
  $('message').textContent=isA?'补充分析固定比较 All − Initial，与下方所选对照无关。ρ = 0.95 相对 ρ = 0 的配对变化为 '+fmt(q.paired_change)+'，95% 区间 ['+fmt(q.low)+', '+fmt(q.high)+']。':'两侧阈值与交互信号，ρ = 0.90。每个种子内三种模型共享同一批 10,000 条测试记录。若满模型的效用增益接近零，低提名成本也可能来自模型没有学到信号。';
  let body=a.map(r=>{
   const ar=sel(r,'all'),br=sel(r,c);
   return '<tr><th>'+(isA?r.rho:names[r.family])+'</th><td>'+fmt(ar.delta_u_pop)+'</td><td>'+fmt(ar.mean)+'</td><td>'+fmt(br.mean)+'</td>'+interval(+r.delta,+r.low,+r.high,s)+'<td>'+[r.wins,r.ties,r.losses].join(' / ')+'</td></tr>';
  }).join('');
  $('content').innerHTML=tbl(isA?'仿真 A · 高斯线性信号与替代变量':'仿真 B · 非线性信号与替代变量','Δu 为满模型相对空模型的效用增益（10⁻³），越高越好。其余成本和差值越低越好。',[isA?'相关系数 ρ':'模型','Δu','All',names[c],'差值','配对差与零线','95% 区间','All 胜 / 平 / 负'],body);
  $('note').textContent='区间按同种子配对差计算，使用双侧 t 区间，未对多重比较调整。仿真 A 的 12 个相关水平共用种子，相关水平之间的变化另按配对差计算。';
 }
}
document.querySelectorAll('select').forEach(el=>el.addEventListener('change',show));show();
</script></body></html>"""
html = root / "results.html"
html.write_text(
    page.replace(
        "__INPUT__",
        json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace(
            "</", "<\\/"
        ),
    ),
    encoding="utf8",
)
print(html)
