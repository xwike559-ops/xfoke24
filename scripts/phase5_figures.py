"""Render paired Phase 5 figures using saved outputs only."""
import argparse
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from matplotlib.font_manager import fontManager
import pandas as pd
import numpy as np
from phase5_train import ROOT, GROUPS

for f in ['msyh.ttc','msyhbd.ttc']:
    p=Path('C:/Windows/Fonts')/f
    if p.exists():
        fontManager.addfont(str(p))
ink,muted,light='#122D42','#486172','#DFE7ED'
blue,orange,teal,berry='#274D9C','#B95222','#00766B','#884386'
pal=[blue,'#268DB2',orange,berry]
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False,
    'axes.spines.left':False,'axes.spines.right':False,'axes.spines.top':False,
    'axes.edgecolor':light,'text.color':ink,'axes.labelcolor':muted,'axes.titleweight':'bold',
    'xtick.color':muted,'ytick.color':muted,'axes.titlecolor':ink,'axes.titlepad':13,
    'xtick.major.size':0,'ytick.major.size':0})


def header(fig,title,sub):
    fig.text(.025,.966,title,va='top',fontsize=18,weight='bold')
    fig.text(.025,.883,sub,va='top',fontsize=10.8,color=muted)


def grid(ax,axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,c=light,lw=.85)
    ax.ticklabel_format(style='plain',axis=axis,useOffset=False)
    (ax.yaxis if axis=='y' else ax.xaxis).set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(pad=8)


def finish(fig,folder,key,foot):
    fig.text(.025,.027,foot,va='bottom',fontsize=10.1,color=muted)
    folder.mkdir(exist_ok=True,parents=True)
    fig.savefig(folder/(key+'.png'),dpi=153,facecolor='white')
    plt.close(fig)


def levels(tab,out):
    fig,axes=plt.subplots(1,2,figsize=(13.4,6.2))
    header(fig,'01    直接采用交互输出，还是先减去本源特征？',
           '固定第 8 轮   /   空心圆为各随机种子的 15 对图像均值，菱形为种子均值。横线表示种子范围。')
    names=['R0    等权直接','R1    等权残差','R2    评分直接','R3    评分残差']
    for j,(ax,col,scl,title) in enumerate(zip(axes,['Qabf','Nabf'],[1,1e4],['Qabf    越靠右越好','Nabf  × 10,000    越靠左越好'])):
        grid(ax,'x')
        for i,((tag,df),color) in enumerate(zip(tab.groupby('method'),pal)):
            vals=df[col].to_numpy()*scl
            ax.plot([vals.min(),vals.max()],[i,i],c=color,lw=1.7)
            ax.scatter(vals,[i]*len(vals),s=53,fc='white',ec=color,lw=1.4,zorder=3)
            ax.scatter(vals.mean(),i,c=color,marker='D',ec='white',s=70,lw=.7,zorder=4)
            ax.text(1.01,i,f'{vals.mean():.6f}' if not j else f'{vals.mean():.3f}',
                    color=color,va='center',transform=ax.get_yaxis_transform(),weight='bold',size=10)
        ax.set(ylim=(3.55,-.55),yticks=range(4),yticklabels=names if not j else list(GROUPS),title=title)
        ax.margins(x=.065)
    fig.subplots_adjust(left=.175,right=.925,top=.727,bottom=.18,wspace=.465)
    finish(fig,out,'01_levels','R3 与 R2 比较独立评分下的残差效果，R1 与 R0 比较固定等权下的残差效果。')


def effects(frames,out):
    names=['R3-R2','R1-R0','interaction','R3-R1','R2-R0','mean_residual']
    labels=['R3 − R2    评分下的残差','R1 − R0    等权下的残差','两者之差    交互项',
            'R3 − R1    残差下的评分','R2 − R0    直接输出下的评分','残差平均效应']
    fig,ax=plt.subplots(figsize=(13.5,7.3))
    header(fig,'02    同种子配对，看看均值背后的方向是否一致',
           'ΔQabf × 1,000   /   圆点表示各随机种子，菱形表示平均值。右侧数字为放大后的均值。')
    grid(ax,'x')
    for i in [0,2,4]:
        ax.axhspan(i-.46,i+.46,color='#F1F6FA',lw=0,zorder=-1)
    ax.axvline(0,c=ink,lw=1.2)
    for j,((label,df),c) in enumerate(zip(frames.items(),[blue,orange])):
        for i,name in enumerate(names):
            x=df.loc[df.contrast==name,'Qabf'].to_numpy()*1000
            y=i+(.142 if j else -.142)
            ax.plot([x.min(),x.max()],[y,y],lw=1.1,c=c)
            ax.scatter(x,[y]*len(x),s=48,fc='white',ec=c,lw=1.6,zorder=3)
            ax.scatter(x.mean(),y,s=64,c=c,ec='white',lw=.7,marker='D',zorder=5,label=label if i==0 else None)
            ax.text(1.012,y,f'{x.mean():+.3f}',color=c,ha='left',va='center',transform=ax.get_yaxis_transform(),size=10)
    ax.set(yticks=range(6),yticklabels=labels,ylim=(5.55,-.55))
    ax.margins(x=.045)
    ax.legend(loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.01))
    fig.subplots_adjust(left=.249,right=.915,bottom=.143,top=.765)
    finish(fig,out,'02_paired','第一行是主比较。第三行是第一行减第二行。两个选模规则共用同一批训练，不能把它们当作独立重复。')


def scenes(tabs,out):
    fig,axes=plt.subplots(2,1,figsize=(13.5,8.2),gridspec_kw={'height_ratios':[4,4]})
    header(fig,'03    改变残差构造后，哪些场景的边缘保留变好了？',
           '第 8 轮   /   逐场景平均 ΔQabf × 1,000。青绿代表提高，橙色代表降低。下图只用于补充检查。')
    cmap=LinearSegmentedColormap.from_list('gains',[orange,'#F8FAFA',teal])
    tables=[]
    for i,t in enumerate(tabs):
        names=['R3-R2','R1-R0','R3-R1','R2-R0']
        ids=[f'pair{k}' for k in range(1,16)] if not i else [f'extra{k}' for k in range(1,5)]
        tables.append(t.pivot(index='contrast',columns='scene',values='Qabf').loc[names,ids].to_numpy()*1000)
    vmax=max(.01,np.percentile(abs(np.concatenate([a.ravel() for a in tables])),95))
    for i,(ax,vals) in enumerate(zip(axes,tables)):
        labels=range(1,16) if not i else ['21 / 22','23 / 24','25 / 26','27 / 28']
        ax.imshow(vals,aspect='auto',cmap=cmap,vmin=-vmax,vmax=vmax)
        ax.set(yticks=range(len(vals)),yticklabels=['R3 − R2','R1 − R0','R3 − R1','R2 − R0'][:len(vals)],
               xticks=range(vals.shape[1]),xticklabels=labels)
        ax.set_title('主验证集   ·   图像对编号' if not i else '补充场景   ·   每两个相似版本合并为一个场景',loc='left',size=12)
        ax.tick_params(pad=7)
        for (r,c),v in np.ndenumerate(vals):
            ax.text(c,r,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>.68*vmax else ink,weight='bold',size=9.5)
    fig.subplots_adjust(left=.103,right=.975,bottom=.145,top=.733,hspace=.57)
    finish(fig,out,'03_scenes','两图共用色阶，上限取绝对差的第 95 百分位。补充场景与主验证集分开统计。')


def cases(root,df,out):
    a=df[df.contrast=='R3-R2'].sort_values('Qabf').iloc[[14,7,0]]
    fig,axes=plt.subplots(3,7,figsize=(15.5,8.2))
    header(fig,'04    从图像回查 R3 和 R2 的差异',
           '按第 8 轮同图平均差选取最高、中位和最低案例，每行展示最接近该图平均差的一次训练。')
    raw=pd.read_csv(out.parent/'last/paired_effects.csv')
    for i,row in enumerate(a.itertuples()):
        x=raw.loc[(raw.scene==row.scene)&(raw.contrast=='R3-R2')]
        seed=int(x.loc[(x.Qabf-row.Qabf).abs().idxmin(),'seed'])
        def img(tag,name):
            p=root/'last'/f's{seed}'/tag/row.scene/(name+'.png')
            return np.asarray(Image.open(p),dtype=float)/255
        f,g=img('R2','fused'),img('R3','fused')
        data=[img('R0','sourceA'),img('R0','sourceB'),f,g,img('R2','mask'),img('R3','mask'),np.abs(f-g).mean(2)*8]
        for j,(values,label) in enumerate(zip(data,['源图 A','源图 B','R2  融合','R3  融合','R2  决策图','R3  决策图','绝对差 × 8'])):
            ax=axes[i,j]
            ax.imshow(values,vmin=0,vmax=1,cmap='inferno' if j==6 else 'viridis',interpolation='nearest')
            ax.axis('off')
            if i==0:
                ax.set_title(label,size=11)
            if j==0:
                ax.text(-.07,.5,f'{row.scene}\n{row.Qabf*1000:+.3f}\n种子 {seed}',transform=ax.transAxes,
                        ha='right',va='center',weight='bold',size=10.5)
    fig.subplots_adjust(left=.077,right=.985,top=.763,bottom=.09,wspace=.04,hspace=.06)
    finish(fig,out,'04_cases','左侧的数值为逐图平均 ΔQabf × 1,000。决策图从紫色 0 到黄色 1，黄色偏向 A。末列为 RGB 平均绝对差放大 8 倍，亮处仅代表两种输出不同。')


def interaction(report,out):
    fig,axes=plt.subplots(1,2,figsize=(12.9,6.25),sharey=True)
    header(fig,'06    减去本源特征的效果是否取决于评分方式？',
           '纵轴为验证集平均 Qabf。每条粗线连接同一种门控的两种输入，细线对应三个种子。两图共用纵轴。')
    for ax,which,title in zip(axes,['last','best'],['固定第 8 轮','验证损失最低']):
        grid(ax)
        data=pd.read_csv(report/which/'by_seed.csv').pivot(index='seed',columns='method',values='Qabf')
        for a,b,color,name in [('R0','R1',teal,'固定等权'),('R2','R3',berry,'独立评分')]:
            v=data[[a,b]].values
            ax.plot([0,1],v.T,color=color,alpha=.25,lw=1.15,marker='o',ms=3)
            ax.plot([0,1],v.mean(0),color=color,lw=2.7,marker='o',ms=8,label=name)
        ax.set(xticks=[0,1],xticklabels=['直接交互输出','交互输出减本源特征'],title=title,xlim=(-.15,1.15))
    fig.subplots_adjust(left=.087,right=.973,top=.735,bottom=.236,wspace=.17)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.055))
    finish(fig,out,'06_interaction','沿同一条线从左到右读。向上表示该门控下减法有利。两条粗线的增量之差是交互项，需结合种子波动解释。')


def directions(root,report,out):
    # Same selection rule as Figure 04. Mark each example with its own paired delta.
    summary=pd.read_csv(report/'last/scene_effects.csv')
    picked=summary[summary.contrast=='R3-R2'].sort_values('Qabf').iloc[[14,7,0]]
    pairs=pd.read_csv(report/'last/paired_effects.csv')
    items=[]
    meta=[]
    for r in picked.itertuples():
        sub=pairs[(pairs.contrast=='R3-R2') & (pairs.scene==r.scene)]
        sel=sub.loc[(sub.Qabf-r.Qabf).abs().idxmin()]
        seed=int(sel.seed)
        meta.append(dict(pair=r.scene,seed=seed,mean=r.Qabf,shown=sel.Qabf))
        def path(tag):return root/'last'/f's{seed}'/tag/r.scene
        def img(tag,name):
            with Image.open(path(tag)/(name+'.png')) as im: return np.asarray(im,dtype=float)/255.
        with np.load(path('R3')/'directions.npz') as data:
            items.append([img('R0','sourceA'),img('R0','sourceB'),img('R3','prior'),img('R3','q1'),img('R3','q2'),
                          data['w0'],data['w1'],img('R3','mask'),img('R3','fused')])
    pd.DataFrame(meta).to_csv(report/'shown_cases.csv',index=False,encoding='utf-8-sig')
    limit=max(z[k].max() for z in items for k in (5,6))
    fig,axes=plt.subplots(3,9,figsize=(17.8,7.8))
    header(fig,'07    追踪 R3 的先验、双向更新和最终选源',
           '第 8 轮   /   A、B 对应源 1、2。先验 P 表示结构差异，Q 是独立评分，两个箭头列表示评分加权后的更新幅值，W 表示融合时取 A 的权重。')
    titles=['源图 A','源图 B','先验 P','评分 Q1','评分 Q2','1 ← 2','2 ← 1','决策图 W','融合图']
    for i,values in enumerate(items):
        for j,v in enumerate(values):
            ax=axes[i,j]
            if j in [0,1,8]:ax.imshow(v)
            else:ax.imshow(v,interpolation='nearest',cmap='magma' if j in [5,6] else 'viridis',vmin=0,vmax=limit if j in [5,6] else 1)
            ax.axis('off')
            if i==0:ax.set_title(titles[j],size=11)
            if j==0:ax.text(-.07,.5,f"{meta[i]['pair']}\n种子 {meta[i]['seed']}",transform=ax.transAxes,ha='right',va='center',size=11,weight='bold')
    fig.subplots_adjust(left=.069,right=.987,top=.745,bottom=.103,wspace=.042,hspace=.054)
    finish(fig,out,'07_directions',f'紫到黄为 0 到 1，黑到浅黄为 0 到 {limit:.3f}。两个方向按通道计算均方根，共用色阶。Q 与更新图原始尺寸为 32 × 32，采用最近邻显示。')


def curves(df,out):
    fig,axes=plt.subplots(1,2,figsize=(12.9,6))
    header(fig,'05    训练损失与验证损失','相同损失定义下的四组曲线。折线为各随机种子的均值，浅色区域为 ±1 个样本标准差。')
    for ax,col,name in zip(axes,['train_loss','val_loss'],['训练损失','验证损失']):
        grid(ax)
        for (tag,part),c in zip(df.groupby('method'),pal):
            g=part.groupby('epoch')[col]
            m=g.mean().to_numpy()
            sd=g.std().fillna(0).to_numpy()
            ax.plot(range(1,9),m,'-o',lw=1.9,ms=4,c=c,label=tag)
            ax.fill_between(range(1,9),m-sd,m+sd,color=c,alpha=.09,lw=0)
        ax.set(title=name,xticks=range(1,9),xlabel='轮次')
    fig.subplots_adjust(top=.72,bottom=.25,left=.083,right=.982,wspace=.26)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.058))
    finish(fig,out,'05_learning','验证损失用于选择辅助分析的检查点，主分析固定第 8 轮。两图纵轴不同。')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--first',type=int,default=3,choices=[1,2,3])
    args=p.parse_args()
    root=args.root.resolve()
    report=root/('report' if args.first==3 else 'preview'+str(args.first))
    out=report/'figures'
    get=lambda name:pd.read_csv(report/(name+'.csv'))
    levels(get('last/by_seed'),out)
    effects({'固定第 8 轮':get('last/effects_by_seed'),'验证损失最低':get('best/effects_by_seed')},out)
    scenes([get('last/scene_effects'),get('extra/scene_effects')],out)
    cases(root,get('last/scene_effects'),out)
    curves(get('training'),out)
    interaction(report,out)
    directions(root,report,out)
    print('Saved figures to',out)
