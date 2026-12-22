"""Create the self-contained Chinese results viewer from the three Segment CSVs."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "analysis" / "regret"
NAMES = dict(
    segment="Segment · 共享权重",
    minpi="原始 MinPI",
    anchor="锚点 MinPI · Anchor",
    coupled="Box · 独立区间",
    relaxed="逐预算松弛",
    two_views="双端点",
    joint="中心联合最优",
    joint_first="单验证表最优",
    maximin="最大化下界",
    bound="有序上界",
    order0="零阶指标",
    order1="一阶指标",
    best6="直接最优六组",
    banzhaf="Banzhaf",
    shapley="Shapley",
    loo="留一法",
    min_delta="最小边际",
    neg_width="下降阈值宽度",
    no_penalty="Anchor 无惩罚",
    single_quota="单阈值惩罚",
    max_drop="最大降幅",
    sfs="逐步前向选择",
    ridge_coef="岭回归系数",
    extra_trees="ExtraTrees",
    f_score="F 检验",
    mi="互信息",
    random="均匀随机",
)
GROUPS = {
    "前沿表现": "regret attained hv igd_plus front_size exceed",
    "风险与决策": "segment_risk box upper delta ties changed inferior",
    "分类": "auc accuracy precision recall f1 balanced_accuracy average_precision",
    "二分类正类": "positive_precision positive_recall positive_f1",
    "回归": "r2 rmse mae",
}
METRICS = " ".join(GROUPS.values()).split()
LABELS = "外部后悔值↓ 可达HV↑ 固定HV↑ IGD+↓ 前沿点数 超界率↓ 线段风险↓ 区间盒风险↓ 松弛上界↓ 最大偏离 并列数 选择不同率 风险更高率↓ AUC↑ 准确率↑ 宏精确率↑ 宏召回率↑ 宏F1↑ 平衡准确率↑ 平均精确率↑ 正类精确率↑ 正类召回率↑ 正类F1↑ R²↑ RMSE↓ MAE↓".split()
TASKS = dict(
    abalone="Abalone",
    breast_cancer="Breast Cancer",
    credit_card_fraud="Credit Card Fraud",
    diabetes="Diabetes",
    digits="Digits",
    gisette="Gisette",
    isolet="ISOLET",
    madelon="Madelon",
    spambase="Spambase",
    wine="Wine",
)


def collect():
    data = defaultdict(dict)
    for table, expected in [("macro", 119), ("tasks", 362), ("folds", 15150)]:
        with (BASE / f"segment_{table}.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            rows = list(csv.DictReader(f))
        if len(rows) != expected or set(rows[0]) - {
            "batch",
            "study",
            "dataset",
            "task",
            "method",
            "fold",
        } != set(METRICS):
            raise ValueError(f"Unexpected {table} scope")
        for row in rows:
            real = row["study"] == "real"
            scope = (
                row.get("dataset", "all") if real else row["batch"] + "_" + row["study"]
            )
            if not real and table == "tasks":
                continue
            unit = row.get("fold", "avg")
            key = scope + "/" + unit
            method = row["method"]
            vals = [float(row[k]) if row[k] else None for k in METRICS]
            if (
                method in data[key]
                or method not in NAMES
                or not all(math.isfinite(x) for x in vals if x is not None)
            ):
                raise ValueError((key, method))
            if not real or scope == "all":
                vals[-2:] = [None, None]
            data[key][method] = vals
    if len(data) != 665 or any(
        len(r) != (27 if k.split("/")[0] in {"all", *TASKS} else 23)
        for k, r in data.items()
    ):
        raise ValueError("Missing scope or methods")
    return dict(
        data=data,
        methods=NAMES,
        tasks=TASKS,
        labels=dict(zip(METRICS, LABELS, strict=True)),
        groups=GROUPS,
    )


HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>八组选六组 · Segment 方法对比</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#17313d;font:14px/1.55 "Segoe UI","Microsoft YaHei",sans-serif}
main{max-width:1340px;margin:auto;padding:26px 3vw}h1{font-size:clamp(23px,3vw,32px);margin:0;letter-spacing:-.5px}
p{margin:6px 0;color:#435b65}small{font-size:12px;color:#506974}b{color:#00645f}
header,.flex,nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap}header,.flex{justify-content:space-between}
button,select{cursor:pointer;color:inherit;font:inherit;border:1px solid #c7d4d8;background:white;padding:6px 11px;border-radius:7px}
button:hover,select:hover{background:#edf5f6}button[aria-pressed=true]{color:white;background:#075d5c;border-color:#075d5c}
nav{margin:14px 0 10px}.badge{padding:4px 12px;border:1px solid #a7c9c6;border-radius:40px;color:#066760}
.frame{background:white;border:1px solid #cedadd;border-radius:12px;overflow:hidden;margin:16px 0}
.tools{padding:15px 16px 10px}.tools nav{margin:0}#hint{font-size:13px}
.grid{overflow:auto;max-height:66vh;border-top:1px solid #d9e1e4}
table{border-spacing:0;width:100%;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}
td,th{padding:8px 13px;border-bottom:1px solid #e6ecee;background:var(--tint,white)}
th{position:sticky;top:0;z-index:2;background:#eaf0f2;padding:0 8px}
th button{font-weight:600;padding:12px 4px;border:0;background:transparent}
td:first-child,th:first-child{position:sticky;left:0;text-align:left;z-index:1}th:first-child{z-index:3;padding:12px}
td:first-child{min-width:180px}tr:hover{--tint:#f0f6fa}.focus{--tint:#dcf3ef;color:#005852;font-weight:bold}
.focus td:first-child{box-shadow:inset 4px 0 #008577}.sort{color:#006965;background:#d3e7e6}
td.win{font-weight:bold;text-decoration:underline;text-decoration-color:#128678;text-underline-offset:4px}
.ord{display:inline-block;color:#617887;width:30px}td small{padding-left:9px;font-weight:400}
details{padding:10px 0}summary{cursor:pointer;font-weight:bold}a{color:#005f63}#tasks button{padding:4px 8px;font-size:13px}
@media(max-width:720px){main{padding:14px 10px}td small{display:none}td,th{padding:7px;font-size:13px}button{padding:5px 7px}td:first-child{min-width:0}}
</style>
<main>
<header><h1>八组选六组 · 方法对比</h1><span class="badge">Segment　/　离线结果</span></header>
<p>从 28 种删除方案中选出保留的六组。外部后悔值衡量这次选择在独立评分表上损失了多少可达超体积，越小越好。</p>
<nav id="studies" aria-label="实验组"></nav>
<nav id="tasks" aria-label="真实任务"></nav>
<div class="flex"><b id="context"></b><select id="unit" aria-label="选择折或模拟编号"></select></div>
<section class="frame">
<div class="tools"><div class="flex"><nav id="metrics" aria-label="指标组"></nav><button id="short">仅看重点方法</button></div>
<p id="hint"></p>
<div class="flex"><small id="note" aria-live="polite"></small><small>↑ 越大越好　↓ 越小越好　下划线为全表最优　点击列名排序</small></div></div>
<div class="grid"><table><thead></thead><tbody></tbody></table></div>
</section>
<details><summary>如何解读这些数字</summary>
<p>真实任务以五折均值汇总，再对任务等权平均。分类指标使用八个分类任务，正类指标使用五个二分类任务，R² 使用两个回归任务。RMSE 与 MAE 保留原单位，请选择 Abalone 或 Diabetes 查看。模拟使用总体效用，未纳入四种仅对真实任务训练的排序法。</p>
<p>原始 MinPI 记录添加特征时的阈值跨越。本文的 Segment 按同一权重混合两张验证评分表，选择最坏后悔值最小的删除组合。理论保证限于这条线段，测试集上的排名可能不同。锚点 MinPI 是另一项对照。</p>
<p>真实任务和首批模拟已用于探索。追加模拟独立报告。独立情形为不相关协变量，替代情形的四对变量组内相关系数为 0.95。并列方案按原规则平均，比例可能为小数。排名依据未舍入值，同值按方法标识排列。无方向标记的列仅作描述。</p>
</details>
<small>本页已内嵌全部显示数据。原始记录　<a href="segment_macro.csv">均值</a>　<a href="segment_tasks.csv">各任务</a>　<a href="segment_folds.csv">各折与模拟</a></small>
</main>
<script id="payload" type="application/json">__DATA__</script>
<script>
const $=s=>document.querySelector(s), {data,methods,tasks,labels,groups}=JSON.parse($('#payload').textContent);
const sources={all:'真实任务',initial_independent:'首批 · 独立',initial_substitutes:'首批 · 替代',fresh_independent:'追加 · 独立',fresh_substitutes:'追加 · 替代'};
const explanations=[
'可达 HV 允许在保留组内重新选模。固定 HV 和 IGD+ 评价验证时选定的前沿。超界率为外部后悔值超过区间盒风险的比例。',
'线段与区间盒代表两种验证情景。最大偏离是外部评分离开区间盒的最大距离。后两列以 Segment 的选择集和线段风险为参照。',
'分类指标评价六组模型。精确率、召回率和 F1 为各类别的宏平均。平均精确率汇总多个阈值。',
'仅二分类任务可用。正类精确率与召回率按固定预测计算。',
'R² 越高越好。RMSE 和 MAE 仅显示在单个真实回归任务中。'];
const ids=Object.keys(labels),sections=Object.keys(groups),core=['segment','minpi','anchor','coupled','joint','two_views','banzhaf'];
let scope='all',unit='avg',tab=0,key='regret',sign=1,short=false;
function button(parent,text,active,fn){
 const b=document.createElement('button'); b.textContent=text;b.setAttribute('aria-pressed',active);b.onclick=fn;parent.appendChild(b);
}
function change(s){
 scope=s;unit='avg';const real=s==='all'||s in tasks;
 for(const [name,map,sel] of [['study',sources,real?'all':s],['task',{all:'十任务均值',...tasks},s]]){
  let bar=$(name==='study'?'#studies':'#tasks');bar.replaceChildren();
  if(name==='task'&&!real)continue;
  for(const [id,text] of Object.entries(map))button(bar,text,id===sel,()=>change(id));
 }
 let units=Object.keys(data).filter(k=>k.startsWith(s+'/')).map(k=>k.split('/')[1]).filter(k=>k!=='avg').sort((a,b)=>a-b);
 $('#unit').innerHTML='<option value="avg">全部均值</option>'+units.map(u=>'<option value="'+u+'">'+(real?'折 ':'模拟种子 ')+u+'</option>').join('');
 $('#unit').hidden=!units.length;
 $('#context').textContent=(tasks[s]||sources[s])+'　·　'+(real?(s==='all'?'10 项任务 × 5 折':'5 折'):(units.length+' 次模拟'))+'　·　'+Object.keys(data[s+'/avg']).length+' 种方法';
 render();
}
const direction=k=>labels[k].endsWith('↑')?-1:1;
function fmt(k,v){
 if(v===null)return '—';
 if(['exceed','changed','inferior'].includes(k))return (100*v).toFixed(2)+'%';
 return v.toFixed(['ties','front_size'].includes(k)?2:6);
}
function render(){
 const rows=data[scope+'/'+unit],all=Object.keys(rows),val=(m,k)=>rows[m][ids.indexOf(k)];
 const available=sections.map(s=>groups[s].split(' ').filter(k=>all.some(m=>val(m,k)!==null)));
 if(!available[tab].length)tab=0;
 const cols=available[tab]; if(!cols.includes(key)){key=cols[0];sign=direction(key)}
 $('#metrics').replaceChildren();
 sections.forEach((s,i)=>{if(available[i].length)button($('#metrics'),s,i===tab,()=>{tab=i;key='';render()})});
 $('#hint').textContent=explanations[tab];
 $('#short').textContent=short?'显示全部方法':'仅看重点方法';
 const sorted=all.sort((a,b)=>((val(a,key)===null)-(val(b,key)===null))||sign*(val(a,key)-val(b,key))||a.localeCompare(b));
 const best=Object.fromEntries(cols.map(k=>[k,Math.min(...all.filter(m=>val(m,k)!==null).map(m=>direction(k)*val(m,k)))]));
 $('thead').innerHTML='<tr><th>序号　方法</th>'+cols.map(k=>'<th class="'+(k===key?'sort':'')+'" aria-sort="'+(k===key?(sign===1?'ascending':'descending'):'none')+'"><button data-col="'+k+'">'+labels[k]+(k===key?(sign===1?' ▴':' ▾'):'')+'</button></th>').join('')+'</tr>';
 document.querySelectorAll('thead button').forEach(b=>b.onclick=()=>{const k=b.dataset.col;sign=key===k?-sign:direction(k);key=k;render()});
 $('tbody').innerHTML=sorted.map((m,i)=>short&&!core.includes(m)?'':'<tr class="'+(m==='segment'?'focus':'')+'"><td><span class="ord">'+(i+1)+'</span>'+methods[m]+'<small>'+m+'</small></td>'+cols.map(k=>{
  const v=val(m,k),win=v!==null&&/[↑↓]/.test(labels[k])&&Math.abs(v*direction(k)-best[k])<1e-12;
  return '<td class="'+(win?'win':'')+'" title="'+(v??'无数据')+'">'+fmt(k,v)+'</td>'
 }).join('')+'</tr>').join('');
 $('#note').textContent='按 '+labels[key]+' '+(sign===1?'升序':'降序')+'　·　Segment '+fmt(key,val('segment',key))+'　·　原始 MinPI '+fmt(key,val('minpi',key));
 $('.grid').scrollTop=0;
}
$('#unit').onchange=e=>{unit=e.target.value;render()};
$('#short').onclick=()=>{short=!short;render()};
change('all');
</script></html>"""


if __name__ == "__main__":
    payload = json.dumps(
        collect(), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    (BASE / "compare.html").write_text(
        HTML.replace("__DATA__", payload), encoding="utf-8"
    )
