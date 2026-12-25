"""Publication plots from paper_eval.py. SVG text remains editable."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image

INK='#153148'
GREY='#5B6B79'
LINE='#DDE5EB'
COLORS=['#61748A','#2872B3','#CC641D','#008774','#953E6C','#7569AA','#AE8933','#3F939F']
LABELS=['True Cross','True Cross + BGDA','FCGCA','FCGCA + BGDA']
TITLES={'Qabf':'Edge transfer  ↑','Nabf':'Artifacts  ↓','MI':'Mutual information  ↑',
        'VIF':'Visual fidelity  ↑','swap_mae':'Image swap MAE  ↓','mask_swap_mae':'Mask swap MAE  ↓'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.right':False,
    'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':LINE,'text.color':INK,
    'axes.labelcolor':GREY,'xtick.color':GREY,'ytick.color':GREY,'axes.titlecolor':INK,
    'axes.titleweight':'semibold','axes.titlepad':9,'svg.fonttype':'none',
    'pdf.fonttype':42,'ps.fonttype':42,'lines.linewidth':1.7,'xtick.major.size':0,'ytick.major.size':0})


def emit(fig,folder,key,args):
    for fmt in args.formats:
        fig.savefig(folder/f'{key}.{fmt}',dpi=args.dpi,bbox_inches='tight',pad_inches=.1,facecolor='white')
    plt.close(fig)


def axes_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=LINE,lw=.65)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(pad=5)


def lineplot(df,args,out):
    fig,axes=plt.subplots(1,2,figsize=(9.2,3.35))
    for ax,key,title in zip(axes,['train_loss','val_loss'],['a    Training objective','b    Validation objective']):
        for i,(tag,group) in enumerate(df.groupby('method',sort=True)):
            g=group.groupby('epoch')[key]
            y=g.mean()
            std=g.std().fillna(0)
            x=y.index.to_numpy()
            ax.fill_between(x,y-std,y+std,color=COLORS[i],alpha=.11,lw=0)
            ax.plot(x,y,marker='os^D'[i],ms=3.3,color=COLORS[i],label=tag+'   '+LABELS[i])
        ax.set(title=title,xlabel='Epoch',ylabel='Loss')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=8))
        axes_grid(ax)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower center',frameon=False,fontsize=8)
    fig.subplots_adjust(left=.08,right=.99,bottom=.26,top=.88,wspace=.32)
    emit(fig,out,'01_convergence',args)


def factorplot(df,args,out):
    fig,axes=plt.subplots(2,3,figsize=(10,5.9))
    for ax,(key,label) in zip(axes.flat,TITLES.items()):
        for i,methods in enumerate((['A4','A7'],['A8','A9'])):
            points=df.pivot(index='seed',columns='method',values=key)[methods].to_numpy()
            color=[COLORS[1],COLORS[2]][i]
            x=np.array([0,1])+(-.036 if i==0 else .036)
            ax.errorbar(x,points.mean(0),yerr=points.std(0,ddof=1) if len(points)>1 else None,
                        color=color,fmt='o-' if i==0 else 's--',ms=5,capsize=4,
                        elinewidth=1.15,label=['True Cross','FCGCA'][i])
            for j,row in enumerate(points):
                ax.scatter(x+.018*(j-len(points)/2),row,s=8,alpha=.45,color=color)
        ax.set_xticks([0,1],['BGDA off','BGDA on'])
        ax.set_xlim(-.24,1.24)
        ax.set_title((key+'     ' if key in ['MI','VIF','Qabf','Nabf'] else '')+label,fontsize=9.3)
        axes_grid(ax)
        ax.ticklabel_format(axis='y',useOffset=False)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),ncol=2,loc='lower center',frameon=False)
    fig.subplots_adjust(wspace=.48,hspace=.46,bottom=.13,top=.93)
    emit(fig,out,'02_factorial',args)


def effectplot(df,args,out):
    df=df.groupby(['contrast','pair'],sort=False)[['Qabf','Nabf']].mean().reset_index()
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.8),sharey=True)
    for i,(ax,metric) in enumerate(zip(axes,['Qabf','Nabf'])):
        ax.axvline(0,color='#8393A4',ls='--',lw=1)
        labels=[]
        for pos,(name,group) in enumerate(df.groupby('contrast',sort=False)):
            y=6-pos
            labels.append(name)
            vals=group[metric].to_numpy()
            rng=np.random.default_rng(2026+pos)
            ax.scatter(vals,y+rng.uniform(-.16,.16,len(vals)),s=10,c='#7EA4C0',alpha=.6,edgecolors='none')
            ax.scatter(vals.mean(),y,s=33,c='#AE4A16',marker='D',zorder=4,edgecolors='white',lw=.6)
        ax.set_title(('a    Δ Qabf  (higher is better)','b    Δ Nabf  (lower is better)')[i])
        ax.set_yticks(range(6,-1,-1),labels)
        ax.grid(axis='y',color=LINE,lw=.5)
        ax.set_axisbelow(True)
        ax.set_ylim(-.5,6.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='x',labelsize=8)
    fig.text(.23,.015,'Each point is one image pair averaged across seeds.   ◆  Mean across pairs',color=GREY,fontsize=8)
    fig.subplots_adjust(left=.22,bottom=.15,wspace=.10)
    emit(fig,out,'03_paired_changes',args)


def panel(path,ax,label,scalar=False):
    im=np.array(Image.open(path))
    ax.imshow(im,cmap='viridis' if scalar else 'gray',vmin=0,vmax=255,interpolation='nearest')
    ax.axis('off')
    ax.set_title(label,fontsize=9)
    return im


def compare(folder,methods,out,args):
    items=['sourceA','sourceB']+methods
    if len(items)>7:
        for i in range(0,len(methods),5):
            compare(folder,methods[i:i+5],out,args)
        return
    fig,axes=plt.subplots(2,len(items),figsize=(1.8*len(items),3.9))
    for j,key in enumerate(items):
        a=panel(folder/(key+'.png'),axes[0,j],['Source A','Source B'][j] if j<2 else key)
        h,w=a.shape[:2]
        side=max(1,min(w,h)//3)
        x,y,side=args.crop or ((w-side)//2,(h-side)//2,side)
        if not (0<=x<x+side<=w and 0<=y<y+side<=h):
            raise ValueError('Crop outside image')
        axes[0,j].add_patch(Rectangle((x-.5,y-.5),side,side,fill=False,ec='#F55B28',lw=1.05))
        axes[1,j].imshow(a[y:y+side,x:x+side],interpolation='nearest',cmap='gray',vmin=0,vmax=255)
        axes[1,j].axis('off')
    fig.subplots_adjust(wspace=.045,hspace=.06,top=.89,bottom=.02,left=.01,right=.99)
    emit(fig,out,f'04_{folder.name}_from_{methods[0]}',args)


def diagnostic(folder,out,args):
    fig,axes=plt.subplots(2,4,figsize=(9.3,4.9))
    for ax,key,label in zip(axes.flat,['prior','Q1','Q2','A9','A4_mask','A7_mask','A8_mask','A9_mask'],
            ['Semantic prior M','Source quality A','Source quality B','A9  /  Fusion',
             'A4  /  Mask','A7  /  Mask','A8  /  Mask','A9  /  Mask']):
        panel(folder/(key+'.png'),ax,label,key!='A9')
    fig.subplots_adjust(left=.01,right=.925,bottom=.025,top=.92,hspace=.24,wspace=.04)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap='viridis'),
                 cax=fig.add_axes([.945,.135,.012,.68]),ticks=[0,.25,.5,.75,1])
    emit(fig,out,'05_'+folder.name+'_diagnostics',args)

def scoreplot(df,args,out):
    fig,axes=plt.subplots(1,4,figsize=(10,2+len(df)*.22),sharey=True)
    for i,key in enumerate(['Qabf','Nabf','MI','VIF']):
        ax=axes[i]
        means=df[key].to_numpy()
        y=np.arange(len(df))
        ax.scatter(means,y,c=[COLORS[j%len(COLORS)] for j in y],s=35)
        ax.set_yticks(y,df.method)
        ax.set_title(key+(' ↓' if key=='Nabf' else ' ↑'))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.ticklabel_format(useOffset=False,axis='x')
        ax.grid(axis='y',color=LINE)
        ax.set_axisbelow(True)
        ax.margins(x=.18,y=.3)
    fig.tight_layout()
    emit(fig,out,'06_metrics',args)


def sensitivity(root,other,folder,args):
    primary=json.loads((root/'protocol.json').read_text(encoding='utf8'))
    secondary=json.loads((other/'protocol.json').read_text(encoding='utf8'))
    for key in ['pairs','train','train_val_sha256','roots']:
        if primary[key]!=secondary[key]:
            raise ValueError(f"Study mismatch in {key}")
    if (primary['checkpoint'],secondary['checkpoint'])!=('swin_fusion_final.pth','best.pth'):
        raise ValueError('Compare final vs best checkpoints in that order')
    data=[pd.read_csv(r/'effects_by_seed.csv') for r in (root,other)]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for panel,(ax,key) in enumerate(zip(axes,['Qabf','Nabf'])):
        ax.axvline(0,ls='--',color=GREY,lw=1)
        for j,frame in enumerate(data):
            color=[COLORS[1],COLORS[2]][j]
            for k,condition in enumerate(['FCGCA | BGDA off','FCGCA | BGDA on','Interaction']):
                vals=frame.loc[frame.contrast==condition,key].to_numpy()
                y=2-k+(.125 if j==0 else -.125)
                ax.plot([0,vals.mean()],[y,y],color=color,alpha=.55,lw=2)
                ax.scatter(vals,[y]*len(vals),s=22,marker='o',edgecolor=color,facecolor='white',zorder=3)
                ax.scatter(vals.mean(),y,marker='D',s=43,color=color,edgecolors='white',lw=.6,zorder=4,
                           label=('Final epoch' if j==0 else 'Minimum validation loss') if k==0 else None)
        ax.set_yticks([2,1,0],['FCGCA with BGDA off','FCGCA with BGDA on','Interaction'] if panel==0 else [])
        ax.set_ylim(-.48,2.5)
        ax.set_title('a   Δ Qabf  /  higher is better' if panel==0 else 'b   Δ Nabf  /  lower is better')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='x',labelsize=8)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=LINE,lw=.5)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.53,.065),frameon=False)
    fig.text(.54,.022,'Open circles show individual seeds. Diamonds show their mean.',ha='center',fontsize=8.5,color=GREY)
    fig.subplots_adjust(left=.20,right=.98,bottom=.245,top=.90,wspace=.16)
    emit(fig,folder,'07_checkpoint_sensitivity',args)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--compare-best',type=Path)
    p.add_argument('--formats',choices=['svg','pdf','png'],nargs='+',default=['png','svg'])
    p.add_argument('--dpi',type=int,default=400)
    p.add_argument('--seed',default=None)
    p.add_argument('--pairs',nargs='+')
    p.add_argument('--crop',nargs=3,type=int,metavar=('X','Y','SIDE'))
    a=p.parse_args()
    root=a.report
    full=pd.read_csv(root/'per_pair.csv',dtype={'seed':str,'method':str,'pair':str},keep_default_na=False)
    seed=a.seed or full.seed.iloc[0]
    methods=full.method.unique().tolist()
    pairs=a.pairs or [full.pair.iloc[0]]
    if seed not in full.seed.unique() or not set(pairs).issubset(full.pair.unique()):
        raise ValueError("Select an existing seed and pair")
    out=root/'figures'
    out.mkdir(exist_ok=True)
    if (root/'training.csv').exists():
        lineplot(pd.read_csv(root/'training.csv'),a,out)
        factorplot(pd.read_csv(root/'by_seed.csv'),a,out)
        effectplot(pd.read_csv(root/'paired_effects.csv'),a,out)
    if a.compare_best:
        sensitivity(root,a.compare_best,out,a)
    scoreplot(pd.read_csv(root/'summary.csv',dtype={'method':str}),a,out)
    for pair in pairs:
        folder=root/'images'/seed/pair
        compare(folder,methods,out,a)
        if (folder/'Q1.png').exists():
            diagnostic(folder,out,a)
    (out/'figure_settings.json').write_text(json.dumps(dict(seed=seed,pairs=pairs,crop=a.crop,dpi=a.dpi, compare_best=str(a.compare_best),
          formats=a.formats),indent=2),encoding='utf8')
    print(out.resolve())


if __name__=='__main__':
    main()
