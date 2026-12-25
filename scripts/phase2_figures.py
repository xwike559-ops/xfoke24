"""Render paired Phase 2 figures using saved outputs only."""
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
from phase2_train import ROOT, GROUPS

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


def factorial(tab,out):
    fig,axes=plt.subplots(1,2,figsize=(12.9,6.15))
    header(fig,'01    加入 BGDA 后，替换瓶颈的收益怎样变化？',
           '第 8 轮   /   每个点是各种子在 15 对验证图上的均值再平均。误差棒表示种子间 ±1 个样本标准差。')
    for ax,col,scale,title in zip(axes,['Qabf','Nabf'],[1,1e4],['Qabf    越高越好','Nabf  × 10,000    越低越好']):
        grid(ax)
        avg=tab.groupby('method')[col].mean()*scale
        sd=tab.groupby('method')[col].std().fillna(0)*scale
        for j,(idx,c,txt) in enumerate([(['A6','A7'],blue,'True Cross'),(['A8','A9'],orange,'F3 独立残差门控')]):
            x=np.array([0.,1.])+.04*(2*j-1)
            y=avg.loc[idx].to_numpy()
            ax.errorbar(x,y,sd.loc[idx],c=c,marker='o',ms=8,linewidth=2.2,elinewidth=1.5,
                        capsize=5,label=txt)
            for k,tag in enumerate(idx):
                other=(['A8','A9'] if j==0 else ['A6','A7'])[k]
                ax.annotate(tag,(x[k],y[k]),xytext=(15 if k==0 else -15,13 if y[k]>=avg[other] else -16),
                            textcoords='offset points',ha='center',va='center',weight='bold',color=c,
                            bbox=dict(boxstyle='round,pad=.12',fc='white',ec='none',alpha=.92))
        ax.set(xticks=[0,1],xticklabels=['关闭 BGDA','开启 BGDA'],xlim=(-.22,1.22),title=title)
        ax.margins(y=.17)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.073))
    fig.subplots_adjust(left=.085,right=.976,top=.728,bottom=.235,wspace=.28)
    finish(fig,out,'01_factor','同一列比较两种瓶颈。沿一条线看 BGDA 的效应。两条线的斜率差对应交互项，误差棒不能代替配对差值。')


def effects(frames,out):
    names=['A9-A7','A8-A6','A7-A6','A9-A8','interaction','F3_mean','BGDA_mean']
    labels=['A9 − A7    BGDA 开启','A8 − A6    BGDA 关闭','A7 − A6    普通交互加 BGDA',
            'A9 − A8    F3 加 BGDA','两项因素的交互效应','F3 的平均效应','BGDA 的平均效应']
    fig,ax=plt.subplots(figsize=(13.5,7.3))
    header(fig,'02    同种子配对，看看均值背后的方向是否一致',
           'ΔQabf × 1,000   /   圆点表示各随机种子，菱形表示平均值。右侧数字为放大后的均值。')
    grid(ax,'x')
    for i in [0,2,4,6]:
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
    ax.set(yticks=range(7),yticklabels=labels,ylim=(6.55,-.55))
    ax.margins(x=.045)
    ax.legend(loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.01))
    fig.subplots_adjust(left=.249,right=.915,bottom=.143,top=.765)
    finish(fig,out,'02_paired','主比较是第一行。交互效应 = (A9 − A7) − (A8 − A6)。两个选模规则共用同一批训练，不能把它们当作独立重复。')


def scenes(tabs,out):
    fig,axes=plt.subplots(2,1,figsize=(13.5,7.2),gridspec_kw={'height_ratios':[3,2]})
    header(fig,'03    替换瓶颈后，哪些场景的边缘保留变好了？',
           '第 8 轮   /   逐场景平均 ΔQabf × 1,000。青绿代表提高，橙色代表降低。下图只用于补充检查。')
    cmap=LinearSegmentedColormap.from_list('gains',[orange,'#F8FAFA',teal])
    tables=[]
    for i,t in enumerate(tabs):
        names=['A9-A7','A8-A6','interaction'] if not i else ['A9-A7','A8-A6']
        ids=[f'pair{k}' for k in range(1,16)] if not i else [f'extra{k}' for k in range(1,5)]
        tables.append(t.pivot(index='contrast',columns='scene',values='Qabf').loc[names,ids].to_numpy()*1000)
    vmax=max(.01,np.percentile(abs(np.concatenate([a.ravel() for a in tables])),95))
    for i,(ax,vals) in enumerate(zip(axes,tables)):
        labels=range(1,16) if not i else ['21 / 22','23 / 24','25 / 26','27 / 28']
        ax.imshow(vals,aspect='auto',cmap=cmap,vmin=-vmax,vmax=vmax)
        ax.set(yticks=range(len(vals)),yticklabels=['A9 − A7','A8 − A6','交互项'][:len(vals)],
               xticks=range(vals.shape[1]),xticklabels=labels)
        ax.set_title('主验证集   ·   图像对编号' if not i else '补充场景   ·   每两个相似版本合并为一个场景',loc='left',size=12)
        ax.tick_params(pad=7)
        for (r,c),v in np.ndenumerate(vals):
            ax.text(c,r,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>.68*vmax else ink,weight='bold',size=9.5)
    fig.subplots_adjust(left=.103,right=.975,bottom=.145,top=.733,hspace=.75)
    finish(fig,out,'03_scenes','两图共用色阶，上限取绝对差的第 95 百分位。补充场景与主验证集分开统计。')


def cases(root,df,out):
    a=df[df.contrast=='A9-A7'].sort_values('Qabf').iloc[[14,7,0]]
    fig,axes=plt.subplots(3,7,figsize=(15.5,8.2))
    header(fig,'04    从图像回查 A9 和 A7 的差异',
           '按第 8 轮同图平均差选取最高、中位和最低案例，每行展示最接近该图平均差的一次训练。')
    raw=pd.read_csv(out.parent/'last/paired_effects.csv')
    for i,row in enumerate(a.itertuples()):
        x=raw.loc[(raw.scene==row.scene)&(raw.contrast=='A9-A7')]
        seed=int(x.loc[(x.Qabf-row.Qabf).abs().idxmin(),'seed'])
        def img(tag,name):
            p=root/'last'/f's{seed}'/tag/row.scene/(name+'.png')
            return np.asarray(Image.open(p),dtype=float)/255
        f,g=img('A7','fused'),img('A9','fused')
        data=[img('A7','sourceA'),img('A7','sourceB'),f,g,img('A7','mask'),img('A9','mask'),np.abs(f-g).mean(2)*8]
        for j,(values,label) in enumerate(zip(data,['源图 A','源图 B','A7  融合','A9  融合','A7  决策图','A9  决策图','绝对差 × 8'])):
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
    factorial(get('last/by_seed'),out)
    effects({'固定第 8 轮':get('last/effects_by_seed'),'验证损失最低':get('best/effects_by_seed')},out)
    scenes([get('last/scene_effects'),get('extra/scene_effects')],out)
    cases(root,get('last/scene_effects'),out)
    curves(get('training'),out)
    print('Saved figures to',out)
