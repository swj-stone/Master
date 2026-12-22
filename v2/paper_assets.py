"""Rebuild manuscript tables and vector figures from the completed v2 study."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator
import matplotlib.patheffects as effects

root=Path(__file__).resolve().parent / 'outputs'
ap=argparse.ArgumentParser()
ap.add_argument('--out',type=Path,default=root/'manuscript'/'tex')
ap.add_argument('--narrow',action='store_true',help='Use a single review column.')
opts=ap.parse_args()
narrow=opts.narrow
out=opts.out
out.mkdir(exist_ok=True,parents=True)
def load(n):
    return pd.read_csv(root/(n+'.csv'))
def write(name,rows):
    (out/(name+'.tex')).write_text('\n'.join(rows)+'\n',encoding='utf8')
def line(*cols):
    return " & ".join(str(c) for c in cols)+r" \\"
def f(x,p=2):
    return (f'{1000*x:.{p}f}').replace('-',r'$-$')
def fmt(x,win,p=2):
    return (r'\textbf{'+f(x,p)+'}') if win else f(x,p)
def interval(lo,hi):
    return f'[{f(lo)}, {f(hi)}]'
families={'linear':'Linear','cart':'CART','lgbm':'LightGBM'}
joint={'segment':'Segment','two_views':'Endpoints','joint':'Center','coupled':'Box',
       'banzhaf':'Banzhaf','robust_banzhaf':'Robust Banzhaf','shapley':'Shapley',
       'minpi':'Threshold MinPI','min_delta':'Min. marginal','single':'Singleton','uniform':'Uniform'}
nom={'initial':'Initial','restricted':'Restricted','all':'All','mean':'Mean','center':'Center',
     'banzhaf_tie':'Banzhaf in $I$','banzhaf':'Banzhaf','single':'Singleton','uniform':'Uniform'}
groups={'joint':joint,'nomination':nom}
comp=load('extended/comparison')
full=load('manuscript/full_summary').query("regime=='pc'").set_index(['panel','family','method'])
real=comp.query("pool=='all' and regime=='pc' and metric=='L'").set_index(['panel','family','method'])
allx=comp.set_index(['pool','regime','metric','panel','family','method'])
up=load('stage2/exp1_upstream_tasks').query("regime=='pc'").groupby(['family','rule']).mean(numeric_only=True)
health=load('stage2/health_check_tasks')
assert len(real)==60 and len(full)==72 and len(health)==14 and set(real.n)=={14}
def compv(idx,p='all',r='pc',m='L'):
    return allx.loc[(p,r,m,*idx),'mean']
def head(n,x):
    return r'\multicolumn{'+str(n)+r'}{@{}l}{\textit{'+x+r'}} \\'
# Use raw means for selecting extrema. Reference and empty fits have no deletion risk.
grows=[]
for tag,alg in groups.items():
    rows=[]
    for k,lab in [('full','Full (8 groups)'),('empty','Intercept'),*alg.items()]:
        vals=[]
        for fam in families:
            idx=tag,fam,k
            u=full.loc[idx,'utility']
            if k in alg:
                a=real.loc[idx,'mean']
                vals.extend([fmt(a,a<=min(real.loc[(tag,fam,q),'mean'] for q in alg)+1e-12),
                             fmt(u,u>=max(full.loc[(tag,fam,q),'utility'] for q in alg)-1e-12)])
            else: vals.extend(['---',f(u)])
        if k==list(alg)[0]: rows.append(r'\midrule')
        rows.append(line(lab,*vals))
    write('rows-'+tag,rows)
    grows.extend([r'\midrule',head(7,'Joint deletion' if tag=='joint' else 'Advance nomination')])
    extended=[]
    for fam,title in families.items():
        extended.extend([r'\midrule',head(9,title)])
        for k,lab in alg.items():
            idx=tag,fam,k
            x=real.loc[idx]
            sides=f'{x.wins}/{x.ties}/{x.losses}' if k!=x.reference else '---'
            extended.append(line(lab,f(x['mean']),f(x['median']),sides,
                f(compv(idx,m='Fixed')),f(compv(idx,m='Rv')),f(compv(idx,r='random')),
                f(compv(idx,p='main')),interval(x.lo95,x.hi95) if k!=x.reference else '---'))
    write('detail-'+tag,extended)
    for k,lab in alg.items():
        vals=[]
        for fam in families:
            a=full.loc[tag,fam,k]
            vals.extend([f(a.gap),interval(a.lo95,a.hi95)])
        grows.append(line(lab,*vals))
write('gains',grows)
# Full vs intercept, one row per task. Read the five-fold means without rounding.
ft=load('manuscript/full_tasks').query("regime=='pc' and panel=='joint'").set_index(['task_id','family','method'])
hrows=[]
for a in health.itertuples():
    x=[ft.loc[(a.task_id,t,'full'),'utility'] for t in families]
    e=[ft.loc[(a.task_id,t,'empty'),'utility'] for t in families]
    np.testing.assert_allclose(x,[a.u_full_linear,a.u_full_cart,a.u_full_lgbm],atol=5.1e-7)
    np.testing.assert_allclose(e,a.u_empty_tst,atol=5.1e-7)
    hrows.append(line(a.display_name,{'binary':'B','multiclass':'M','regression':'R'}[a.task_type],
        f'{a.n_total:,}',f'{a.p_raw:,}',a.group_size_range,*[f(q,1) for q in [e[0]]+x]))
write('tasks',hrows)
xrows=[]
for k,lab in joint.items():
    xrows.append(line(lab,*[f(up.loc[(fam,k),q]) for fam in families for q in ['Delete','Choose']]))
write('parts',xrows)
qr=load('extended/quota_summary').query("regime=='pc'").set_index(['family','quota'])
write('quotas',[line(f'{alpha:g}',*[s for fam in families for s in (f(qr.loc[(fam,alpha),'L']),round(qr.loc[(fam,alpha),'all28']*70))]) for alpha in sorted(qr.index.unique(1))])
r3=load('stage2/exp2_nomination_r3_summary').query("pool=='all' and metric=='L'")
write('triple',[line(families[t.family],t.stage[1],*[f(x) if np.isfinite(x) else '---' for x in [t.initial,t.restricted,t['all'],t['mean'],t.center,t.step1_proxy]]) for _,t in r3.sort_values(['family','stage']).iterrows()])
srows=[]
for sim,rho,fam,lab in [('A',0,'linear','A, 0'),('A',.95,'linear','A, .95'),('B',.90,'linear','B, Linear'),('B',.90,'cart','B, CART'),('B',.90,'lgbm','B, LightGBM')]:
    x=load('stage3/sim'+sim+'_summary').query('rho==@rho and family==@fam').set_index(['metric','method'])
    for j,r in enumerate(('L','Fixed','Rv')):
        vals=[x.loc[(r,k),'mean'] for k in list(nom)[:5]]
        srows.append(line(lab if j==0 else '',{'L':'$L$','Fixed':'Fixed','Rv':'$R_v$'}[r],
                       *[fmt(z,z==min(vals)) for z in vals]))
    srows.append(r'\addlinespace[2pt]')
write('simulation',srows[:-1])
refrows=[]
realref=load('extended/cross_reference_summary').query("metric=='L' and regime=='pc'")
simref=load('extended/simA_reference_summary').query("metric=='L' and rho==0.95")
for fam,lab in [*families.items(),('sim',r'A, $\rho=0.95$')]:
    for q in ['G','H']:
        v=(simref if fam=='sim' else realref[realref.family==fam]).query('target==@q').iloc[0]
        n=round(v.changed) if fam=='sim' else round(v.changed*70)
        refrows.append(line(lab if q=='G' else '','$'+q+'$',f(v.G_all),f(v.H_all),f(v.H_minus_G),n if q=='G' else ''))
write('compare-ref',refrows)
# Matched contrasts computed upstream from 50,000 paired task resamples.
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.1,'axes.labelsize':8,
    'xtick.labelsize':7.5,'ytick.labelsize':7.75,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.55,
    'axes.edgecolor':'#8A989D','text.color':'#162C38','axes.labelcolor':'#233845',
    'xtick.color':'#354B55','ytick.color':'#203844','xtick.major.size':2.2,'ytick.major.size':0,
    'lines.solid_capstyle':'round','pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':True})
ink='#183B56'; teal='#007D77'; copper='#BB501A'; pale='#DBE3E6'
colors=[ink,teal,copper]; marks=['o','s','^']
def save(fig,n):
    if narrow:
        # A separate one-column layout for the anonymous two-column paper.
        a=fig.axes
        if n=='paired-risk':
            positions=[[.167,.204,.31,.597],[.674,.204,.31,.597]]
            titles=['a  Joint deletion','b  Nomination']
            a[1].set_title(titles[1],loc='left')
            for x in a:x.set_xticks(x.get_xticks()[::2])
        elif n=='withdrawals':
            positions=[[.31+j*.236,.206,.207,.56] for j in range(3)]
            titles=list(families.values())
            a[0].set_yticks(range(8),['1   Radius','2   Concave pts','3   Texture','4   Texture SE','5   Smoothness','6   Compactness','7   Symmetry','8   Compact. SE'])
            fig.texts[0].set_fontsize(7)
        else:
            positions=[[.129,.202,.341,.586],[.671,.202,.312,.586]]
            titles=['a  Linear','b  Nonlinear']
            a[0].set_xlabel('Correlation')
            a[0].set_ylabel('Cost difference')
            a[0].set_xticks([0,.5,1],['0','.5','1'])
            a[1].set_xticks([-16,-8,0])
            a[1].set_xlabel('Cost difference')
        fig.set_size_inches(3.25,2.14)
        for x,name,pos in zip(a,titles,positions):
            x.set_position(pos)
            x.set_title(name,loc='left',fontsize=7.25,pad=4.5)
            x.tick_params(labelsize=6.8,pad=1.3)
            x.xaxis.label.set_fontsize(7)
            x.yaxis.label.set_fontsize(7)
        for lg in fig.legends:
            for txt in lg.get_texts():txt.set_fontsize(6.8)
    for ext in ['pdf','png']:
        fig.savefig(out/f'{n}.{ext}',dpi=320,facecolor='white')
    plt.close(fig)
def legend(fig,names,cs,ms,loc=(.5,.99)):
    handles=[Line2D([],[],color=c,marker=m,markersize=4,lw=1,markeredgewidth=0.35) for c,m in zip(cs,ms)]
    fig.legend(handles,names,loc='upper center',bbox_to_anchor=loc,frameon=False,
               handletextpad=.5,handlelength=1.65,columnspacing=.9 if narrow else 2.1,fontsize=6.8 if narrow else 7.9,ncol=len(names),borderaxespad=0)
def title(ax,t):
    ax.set_title(t,loc='left',fontweight=700,fontsize=8.65,pad=6,color=ink)
def dot(ax,x,l,h,y,i):
    ax.plot([l,h],[y,y],lw=1.13,color=colors[i],zorder=2)
    ax.plot(x,y,marks[i],color=colors[i],mec='white',mew=.35,ms=4.1,zorder=3)
fig=plt.figure(figsize=(5.5,2.48))
legend(fig,list(families.values()),colors,marks)
for j,(tag,keys) in enumerate([('joint',['joint','two_views','banzhaf','coupled']),('nomination',['initial','restricted','mean','center'])]):
    ax=fig.add_axes([.147 if j==0 else .666,.20,.309,.60])
    for y,k in enumerate(keys):
        if y%2==0:ax.axhspan(y-.49,y+.49,color='#F0F4F5',lw=0,zorder=0)
        for i,fam in enumerate(families):
            z=real.loc[tag,fam,k]
            dot(ax,z['diff']*1000,z.lo95*1000,z.hi95*1000,y+(i-1)*.245,i)
    ax.set_yticks(range(4),[groups[tag][k] for k in keys])
    vals=real.loc[[(tag,t,k) for t in families for k in keys]]
    low,high=(vals.lo95.min()*1000,vals.hi95.max()*1000)
    mx=max(6,2*np.ceil(max(high,-low)/2))
    ax.set_xlim(-mx-.25,mx+.25);ax.set_xticks([-mx,-mx/2,0,mx/2,mx])
    ax.set_ylim(3.55,-.55);ax.axvline(0,color='#647984',lw=.8,zorder=1)
    ax.set_xlabel(('Segment' if j==0 else 'All')+' − comparator',labelpad=2)
    title(ax,('a   Joint deletion','b   Advance nomination')[j])
save(fig,'paired-risk')
# An initial-zero group may incur a positive extra cost after another withdrawal.
d=load('stage2/fig2_breast_cancer_profile')
fig=plt.figure(figsize=(5.5,2.25))
for j,(fam,lab) in enumerate(families.items()):
    ax=fig.add_axes([.297+j*.239,.206,.207,.573])
    a=d[d.family==fam].sort_values('group')
    start=a.initial_cost.to_numpy()*1000;end=a.conditional_cost.to_numpy()*1000
    assert np.all(end>=start-1e-10) and end.max()<=36
    for i,(x,y) in enumerate(zip(start,end)):
        if i%2==0:ax.axhspan(i-.49,i+.49,color='#F1F4F5',lw=0)
        ax.plot(np.sqrt([x,y]),[i,i],color='#75929E',lw=1.3)
        ax.plot(np.sqrt(y),i,'o',ms=4.2,mew=.36,mec='white',color=copper,zorder=4)
        ax.plot(np.sqrt(x),i,'o',ms=4.3 if abs(np.sqrt(x)-np.sqrt(y))>.13 else 6,mew=.9,mfc='white' if abs(np.sqrt(x)-np.sqrt(y))>.13 else 'none',mec=ink,zorder=5)
    ax.set_yticks(range(8),['1   Radius','2   Concave points','3   Texture','4   Texture SE','5   Smoothness','6   Compactness','7   Symmetry','8   Compactness SE'] if j==0 else ['']*8)
    ax.set_xticks([0,1,3,6],['0','1','9','36']);ax.set_xlim(-.33,6.25);ax.set_ylim(7.52,-.52)
    title(ax,'abc'[j]+'   '+lab)
fig.text(.51,.012,'Validation cost (×10⁻³, square-root scale)',ha='center',fontsize=8)
legend_items=[Line2D([],[],ls='',marker='o',ms=4.5,mew=.95,mec=c,mfc=mfc) for c,mfc in [(ink,'white'),(copper,copper)]]
fig.legend(legend_items,['Initial cost','Worst conditional cost'],loc='upper center',bbox_to_anchor=(.5,1.02),frameon=False,ncol=2,handletextpad=.1,fontsize=6.8 if narrow else 8)
save(fig,'withdrawals')
# Simulation A uses exact population utility. Simulation B uses the same test rows within a seed.
a=load('stage3/simA_contrasts').query("metric=='L' and left=='all'")
b=load('stage3/simB_contrasts').query("metric=='L' and left=='all'")
fig=plt.figure(figsize=(5.5,2.54))
ax=fig.add_axes([.115,.196,.376,.604]);bx=fig.add_axes([.65,.196,.331,.604])
cmps=['initial','restricted','mean']
legend(fig,['All − '+nom[k] for k in cmps],colors,marks)
for i,k in enumerate(cmps):
    z=a[a.right==k].sort_values('rho')
    ax.fill_between(z.rho,z.low*1000,z.high*1000,color=colors[i],alpha=.14,lw=0)
    ax.plot(z.rho,z.delta*1000,lw=1.15,color=colors[i],marker=marks[i],markersize=3.25,
            markeredgecolor='white',markeredgewidth=.32,zorder=3)
    for j,fam in enumerate(families):
        z=b[(b.family==fam)&(b.right==k)].iloc[0]
        dot(bx,z.delta*1000,z.low*1000,z.high*1000,j+(i-1)*.21,i)
ax.set(xlim=(-.018,1.02),ylim=(-16.4,1.65),yticks=[-16,-12,-8,-4,0],xlabel='Signal–proxy correlation')
ax.set_xticks([0,.25,.5,.75,1],['0','.25','.50','.75','1'])
ax.set_ylabel('Paired cost difference',labelpad=1)
ax.axhline(0,c='#657E88',lw=.7);ax.grid(axis='y',color=pale,lw=.45)
bx.set_yticks(range(3),list(families.values()))
bx.set(xlim=(-18,1.5),ylim=(2.5,-.5),xticks=[-16,-12,-8,-4,0],xlabel='Paired cost difference')
bx.axvline(0,c='#657E88',lw=.7);bx.axhspan(.5,1.5,color='#F1F4F5',lw=0)
title(ax,'a   Linear response');title(bx,'b   Nonlinear response')
save(fig,'substitution')
print('Rendered',out)
