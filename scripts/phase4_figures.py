"""Render paired Phase 4 figures using saved outputs only."""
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
from phase4_train import ROOT, GROUPS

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
    header(fig,'01    同一张结构先验，放在哪里更有用？',
           '固定第 8 轮   /   空心圆为各随机种子的 15 对图像均值，菱形为种子均值。横线表示种子范围。')
    names=['I0    不注入','I1    输出加权','I2    关系偏置','I3    键位偏置']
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
    finish(fig,out,'01_levels','I1、I2、I3 使用相同的结构先验。先看 I2 对 I1 的变化，再看 I3 对 I1 的变化。')


def effects(frames,out):
    names=['I2-I1','I1-I0','I2-I0','I3-I1','I2-I3','I3-I0']
    labels=['I2 − I1    关系偏置与输出加权','I1 − I0    输出加权','I2 − I0    关系偏置',
            'I3 − I1    键位加权与输出加权','I2 − I3    两种偏置','I3 − I0    键位偏置']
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
    finish(fig,out,'02_paired','第一行是主比较。第四行用同样的 1 + p 因子改变加权位置。两个选模规则共用同一批训练，不能把它们当作独立重复。')


def scenes(tabs,out):
    fig,axes=plt.subplots(2,1,figsize=(13.5,8.2),gridspec_kw={'height_ratios':[4,4]})
    header(fig,'03    改变注入方式后，哪些场景的边缘保留变好了？',
           '第 8 轮   /   逐场景平均 ΔQabf × 1,000。青绿代表提高，橙色代表降低。下图只用于补充检查。')
    cmap=LinearSegmentedColormap.from_list('gains',[orange,'#F8FAFA',teal])
    tables=[]
    for i,t in enumerate(tabs):
        names=['I2-I1','I1-I0','I2-I0','I3-I1']
        ids=[f'pair{k}' for k in range(1,16)] if not i else [f'extra{k}' for k in range(1,5)]
        tables.append(t.pivot(index='contrast',columns='scene',values='Qabf').loc[names,ids].to_numpy()*1000)
    vmax=max(.01,np.percentile(abs(np.concatenate([a.ravel() for a in tables])),95))
    for i,(ax,vals) in enumerate(zip(axes,tables)):
        labels=range(1,16) if not i else ['21 / 22','23 / 24','25 / 26','27 / 28']
        ax.imshow(vals,aspect='auto',cmap=cmap,vmin=-vmax,vmax=vmax)
        ax.set(yticks=range(len(vals)),yticklabels=['I2 − I1','I1 − I0','I2 − I0','I3 − I1'][:len(vals)],
               xticks=range(vals.shape[1]),xticklabels=labels)
        ax.set_title('主验证集   ·   图像对编号' if not i else '补充场景   ·   每两个相似版本合并为一个场景',loc='left',size=12)
        ax.tick_params(pad=7)
        for (r,c),v in np.ndenumerate(vals):
            ax.text(c,r,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>.68*vmax else ink,weight='bold',size=9.5)
    fig.subplots_adjust(left=.103,right=.975,bottom=.145,top=.733,hspace=.57)
    finish(fig,out,'03_scenes','两图共用色阶，上限取绝对差的第 95 百分位。补充场景与主验证集分开统计。')


def cases(root,df,out):
    a=df[df.contrast=='I2-I1'].sort_values('Qabf').iloc[[14,7,0]]
    fig,axes=plt.subplots(3,7,figsize=(15.5,8.2))
    header(fig,'04    从图像回查 I2 和 I1 的差异',
           '按第 8 轮同图平均差选取最高、中位和最低案例，每行展示最接近该图平均差的一次训练。')
    raw=pd.read_csv(out.parent/'last/paired_effects.csv')
    for i,row in enumerate(a.itertuples()):
        x=raw.loc[(raw.scene==row.scene)&(raw.contrast=='I2-I1')]
        seed=int(x.loc[(x.Qabf-row.Qabf).abs().idxmin(),'seed'])
        def img(tag,name):
            p=root/'last'/f's{seed}'/tag/row.scene/(name+'.png')
            return np.asarray(Image.open(p),dtype=float)/255
        f,g=img('I1','fused'),img('I2','fused')
        data=[img('I0','sourceA'),img('I0','sourceB'),f,g,img('I1','mask'),img('I2','mask'),np.abs(f-g).mean(2)*8]
        for j,(values,label) in enumerate(zip(data,['源图 A','源图 B','I1  融合','I2  融合','I1  决策图','I2  决策图','绝对差 × 8'])):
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


def mechanism(report,out):
    tab=pd.read_csv(report/'window_probe.csv')
    fig,axes=plt.subplots(1,2,figsize=(13,6.25))
    header(fig,'06    保持同一块的输入和权重不变，观察三种加权方式',
        '取 I2 种子 45 的第 8 轮模型。每块都使用原始 I2 输入，分别测试三种公式，并和该块临时关闭先验的输出比较。')
    for i,(metric,title) in enumerate([('attn_tv','注意力概率的总变差距离'),('relative_rms','窗口输出的相对均方根差')]):
        ax=axes[i]
        grid(ax)
        for color,tag,desc,mark in zip(pal[1:],['I1','I2','I3'],['输出加权','关系偏置','键位偏置'],['o','D','^']):
            series=tab[tab.method==tag].groupby('block')[metric].mean()
            ax.plot(series.index,series.values,color=color,marker=mark,lw=1.9,label=tag+'  '+desc)
        ax.set(title=title,xticks=range(1,9),xlabel='窗口注意力块编号')
    fig.subplots_adjust(left=.077,right=.975,top=.72,bottom=.265,wspace=.24)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.06))
    finish(fig,out,'06_window','奇数块为常规窗口，偶数块为移位窗口。数值越大表示改动越大，无法据此判定融合质量。左图的 I1 为零，因其在注意力计算之后才加权。')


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
    mechanism(report,out)
    print('Saved figures to',out)
