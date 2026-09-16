"""Reproduce Q1-Q5 vs KOSPI200 price-index charts from saved backtests."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
results = json.loads((HERE.parent/'resume-results.json').read_text())
benchmark_file = HERE.parent/'benchmark.csv'
bm = pd.read_csv(benchmark_file,index_col=0,parse_dates=True)['IKS200'].sort_index()
assert bm.index.is_unique
names = {'cnn':'CNN (20-day)', 'cnn_mean':'CNN ensemble (5 / 20 / 60-day)', 'transformer':'Transformer', 'mfd':'MFD'}
colors = {'Q1':'#3B82F6','Q2':'#06B6D4','Q3':'#16A34A','Q4':'#F59E0B','Q5':'#DC2626','BM':'#111827'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#374151','axes.titleweight':'bold','savefig.facecolor':'white','axes.axisbelow':True})
curves = {}; summaries = []; sources = {}; common_dates = None
for model, result in results.items():
    folder=HERE.parent/Path(result['path']); info=json.loads((folder/'info.json').read_text())
    nav=pd.read_csv(folder/'nav.csv',index_col=0,parse_dates=True)
    assert nav.index.is_unique and nav.index.is_monotonic_increasing
    if common_dates is None: common_dates=nav.index
    else: assert nav.index.equals(common_dates), 'Models must use identical comparison dates'
    aligned=bm.reindex(nav.index)
    assert np.isfinite(aligned).all() and (aligned>0).all(), 'Missing/invalid BM: do not fill silently'
    wealth=nav/float(info['initial_cash'])
    wealth['BM']=aligned/aligned.iloc[0]
    assert np.isfinite(wealth.to_numpy()).all()
    cumulative=wealth-1
    drawdown=wealth/wealth.cummax().clip(lower=1)-1
    curves[model]=(cumulative,drawdown)
    pd.concat({'cumulative_return':cumulative,'drawdown':drawdown},axis=1).to_csv(HERE/f'{model}_chart_data.csv')
    saved_metrics=pd.read_csv(folder/'metrics.csv',index_col=0)
    for group in wealth.columns:
        total=float(cumulative[group].iloc[-1]);mdd=float(drawdown[group].min())
        if group!='BM':
            assert np.isclose(total,saved_metrics.loc[group,'total_return'])
            assert np.isclose(mdd,saved_metrics.loc[group,'max_drawdown'])
        summaries.append(dict(model=model,portfolio=group,total_return=total,max_drawdown=mdd,excess_return_vs_bm_pp=(total-cumulative.BM.iloc[-1])*100,mdd_date=str(drawdown[group].idxmin().date())))
    sources[model]={'folder':str(folder.relative_to(HERE.parent)),'nav_sha256':hashlib.sha256((folder/'nav.csv').read_bytes()).hexdigest(),'unsettled_positions':info['open_positions']}

start,end=common_dates[0].date(),common_dates[-1].date()
subtitle=f'{start} to {end} | Month-end | Same-close execution (lag=0) | Costs: 0 bps'
footnote='BM: KOSPI 200 price index (IKS200), buy-and-hold from first signal close. No dividends.\nProvisional NAV: unsettled holdings marked at last observed price; corporate-action settlements not included.'
def draw(ax,frame,kind,compact=False):
    for group in frame.columns:
        val=frame[group].iloc[-1] if kind=='return' else frame[group].min()
        label=f'{group if group!="BM" else "BM KOSPI 200"}  {val:+.1%}'
        ax.plot(frame.index,frame[group],label=label,color=colors[group],lw=2.4 if group=='BM' else 1.5,ls='--' if group=='BM' else '-',alpha=1 if group=='BM' else .9,zorder=5 if group=='BM' else 3)
        if kind=='drawdown':
            date=frame[group].idxmin();ax.scatter([date],[val],s=20,color=colors[group],zorder=6)
    ax.axhline(0,color='#9CA3AF',lw=.65)
    ax.grid(True,alpha=.2)
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_xlim(common_dates[0],common_dates[-1])
    ax.set_ylabel('Cumulative return' if kind=='return' else 'Drawdown from peak')
    ax.legend(loc='upper left' if kind=='return' else 'lower left',ncol=2 if compact else 3,fontsize=8.5,framealpha=.92)
    if kind=='drawdown': ax.set_ylim(bottom=min(x[1].min().min() for x in curves.values())-.04,top=.025)
    else: ax.set_ylim(bottom=min(x[0].min().min() for x in curves.values())-.05,top=max(x[0].max().max() for x in curves.values())+.15)

for model,(cumulative,dd) in curves.items():
    fig,axes=plt.subplots(2,1,figsize=(13,9),sharex=True,gridspec_kw={'height_ratios':[1.4,1]})
    draw(axes[0],cumulative,'return');draw(axes[1],dd,'drawdown')
    fig.suptitle(f'{names[model]} | Q1-Q5 vs KOSPI 200',x=.08,ha='left',fontsize=18,fontweight='bold')
    fig.text(.08,.932,subtitle,fontsize=10,color='#4B5563')
    axes[0].set_title('Cumulative return (legend: final return)',loc='left',fontsize=11)
    axes[1].set_title('Drawdown (legend and dots: maximum drawdown)',loc='left',fontsize=11)
    fig.text(.08,.02,footnote,fontsize=8.3,color='#4B5563')
    fig.subplots_adjust(left=.08,right=.975,top=.875,bottom=.105,hspace=.22)
    for ext in ('png','pdf'):fig.savefig(HERE/f'{model}_performance.{ext}',dpi=200)
    plt.close(fig)
for kind,index,title in [('return',0,'Cumulative returns'),('drawdown',1,'Drawdowns and MDD')]:
    fig,axes=plt.subplots(2,2,figsize=(17,11),sharex=True,sharey=True)
    for ax,(model,frames) in zip(axes.flat,curves.items()):
        draw(ax,frames[index],kind,compact=True);ax.set_title(names[model],loc='left',fontsize=13)
    fig.suptitle(f'{title} | Every quintile vs KOSPI 200',x=.07,ha='left',fontsize=20,fontweight='bold')
    fig.text(.07,.933,subtitle,fontsize=11,color='#4B5563')
    fig.text(.07,.019,footnote,fontsize=9,color='#4B5563')
    fig.subplots_adjust(left=.07,right=.98,top=.88,bottom=.11,hspace=.24,wspace=.16)
    for ext in ('png','pdf'):fig.savefig(HERE/f'all_models_{kind}.{ext}',dpi=200)
    plt.close(fig)
pd.DataFrame(summaries).to_csv(HERE/'performance_vs_bm.csv',index=False)
(HERE/'chart_manifest.json').write_text(json.dumps({'benchmark':'IKS200 / KOSPI 200 price index','benchmark_sha256':hashlib.sha256(benchmark_file.read_bytes()).hexdigest(),'start':str(start),'end':str(end),'normalization':'Q NAV / initial cash; BM / first signal close','drawdown':'wealth / max(1, running peak) - 1','sources':sources},indent=2))
print(pd.DataFrame(summaries).to_string(index=False))
print('Saved charts to',HERE)
