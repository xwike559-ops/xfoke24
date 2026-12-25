"""Render the six-group validation figures. No model loading or training."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image
from screen_fcgca import GROUPS, DEFAULT

ink,muted,grid='#112E41','#4D6472','#DEE7EA'
teal,orange,blue='#00796E','#BC4814','#3157A3'
pal=['#52687A','#6D589B','#00858B','#BB6D0B','#1D50A5','#AA4064']
titles=['普通交叉注意力','独立 · 输入','互补 · 输入','独立 · 残差','互补 · 残差','等权 · 残差']
for font in ('msyh.ttc','msyhbd.ttc'):
    p=Path('C:/Windows/Fonts')/font
    if p.exists():
        font_manager.fontManager.addfont(str(p))
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'axes.unicode_minus':False,
    'axes.spines.left':False,'axes.spines.right':False,'axes.spines.top':False,
    'axes.edgecolor':grid,'text.color':ink,'axes.labelcolor':muted,
    'xtick.color':muted,'ytick.color':muted,'axes.titlecolor':ink,'axes.titleweight':'bold',
    'axes.titlepad':12,'xtick.major.size':0,'ytick.major.size':0})

def header(fig,title,sub):
    fig.text(.025,.969,title,va='top',size=18,weight='bold')
    fig.text(.025,.895,sub,va='top',size=11,color=muted)

def footer(fig,text):
    fig.text(.026,.023,text,va='bottom',color=muted,size=10.4)

def decorate(ax,axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,c=grid,lw=.8)
    ax.tick_params(pad=7)
    ax.ticklabel_format(style='plain',axis=axis,useOffset=False)
    (ax.yaxis if axis=='y' else ax.xaxis).set_major_locator(MaxNLocator(nbins=5))

def save(fig,folder,key):
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/(key+'.png'),dpi=165,facecolor='white')
    plt.close(fig)

def losses(train,out):
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.2))
    header(fig,'01    各组是否学到了相近的训练目标？','左图看收敛速度，右图看同一轮的验证损失。各线对随机种子取均值，纵轴刻度不同。')
    for ax,col,title in zip(axes,['train_loss','val_loss'],['训练损失','验证损失']):
        decorate(ax)
        for (tag,g),c in zip(train.groupby('method'),pal):
            m=g.groupby('epoch')[col].mean()
            ax.plot(m.index,m,'o-',c=c,ms=4,lw=2,label=tag)
        ax.set(xticks=range(1,9),xlabel='轮次',title=title)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=6,frameon=False,loc='lower center',bbox_to_anchor=(.5,.062))
    footer(fig,'按验证损失选择权重时，每次训练独立取最小值。主结果统一用第 8 轮。')
    fig.subplots_adjust(top=.735,bottom=.25,left=.083,right=.977,wspace=.29)
    save(fig,out,'01_loss')

def levels(df,out):
    fig,axes=plt.subplots(1,2,figsize=(13.2,6.35))
    header(fig,'02    谁保留了更多边缘，谁引入了更少伪影？','第 8 轮验证集  /  小圆点为各随机种子的 15 对均值，菱形为跨种子均值。线段覆盖种子最小值至最大值。')
    for k,(ax,col,scale,title) in enumerate(zip(axes,['Qabf','Nabf'],[1,1e4],['Qabf    越靠右越好','Nabf  × 10,000    越靠左越好'])):
        decorate(ax,'x')
        for i,((tag,g),c) in enumerate(zip(df.groupby('method'),pal)):
            x=g[col]*scale
            ax.plot([x.min(),x.max()],[i,i],c=c,lw=2)
            ax.scatter(x,np.arange(len(x))*0+i,fc='white',ec=c,s=54,lw=1.35,zorder=3)
            ax.scatter(x.mean(),i,marker='D',c=c,s=64,ec='white',lw=.75,zorder=4)
            ax.text(1.014,i,f'{x.mean():.6f}' if not k else f'{x.mean():.3f}',color=c,
                    ha='left',va='center',transform=ax.get_yaxis_transform(),size=10.5,weight='bold')
        ax.set(yticks=range(6),yticklabels=[f'{s}   {t}' if not k else s for s,t in zip(GROUPS,titles)],ylim=(5.55,-.55),title=title)
        ax.margins(x=.09)
    fig.subplots_adjust(top=.732,bottom=.173,left=.181,right=.917,wspace=.465)
    footer(fig,'F1 / F2 在注意力的 Value 输入端调权。F3 / F4 / F5 在残差映射与归一化后调权。F0 直接相加双向注意力输出。')
    save(fig,out,'02_levels')

def changes(entries,out):
    names=['F2-F1','F4-F3','F4-F2','F3-F1','F4-F5','F4-F0','interaction']
    labels=['F2 − F1    输入端改互补','F4 − F3    残差端改互补','F4 − F2    互补移至残差','F3 − F1    独立移至残差',
            'F4 − F5    学习相对固定','F4 − F0    相对普通交互','两项因素的交互效应']
    fig,ax=plt.subplots(figsize=(12.8,7.1))
    header(fig,'03    一个改动带来的收益，换种子和选模规则后还在吗？','横轴为 ΔQabf × 1,000。每个圆点对应同种子、同一批图的平均差，菱形为跨种子均值。正值在零线右侧。')
    decorate(ax,'x')
    for i in (0,2,4,6):
        ax.axhspan(i-.47,i+.47,color='#F3F7FA',lw=0,zorder=-1)
    ax.axvline(0,c=ink,lw=1.2)
    for j,((caption,df),color) in enumerate(zip(entries.items(),(blue,orange))):
        for n,name in enumerate(names):
            x=df.loc[df.contrast==name,'Qabf']*1000
            y=n+(-.145 if j==0 else .145)
            ax.plot([x.min(),x.max()],[y,y],c=color,lw=1.1)
            ax.scatter(x,[y]*len(x),fc='white',ec=color,s=43,lw=1.4,zorder=3)
            ax.scatter(x.mean(),y,c=color,s=52,ec='white',marker='D',lw=.65,zorder=4,label=caption if n==0 else None)
            ax.text(1.015,y,f'{x.mean():+.3f}',color=color,va='center',ha='left',transform=ax.get_yaxis_transform(),size=10)
    ax.set(ylim=(6.56,-.56),yticks=range(7),yticklabels=labels)
    ax.margins(x=.045)
    fig.subplots_adjust(top=.771,bottom=.148,left=.225,right=.911)
    ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.0),frameon=False)
    footer(fig,'交互效应 = (F4 − F3) − (F2 − F1)，衡量互补约束的增益在两个作用位置上相差多少。')
    save(fig,out,'03_effects')

def gates(df,out):
    df=df[df.method!='F0']
    fig,axes=plt.subplots(1,3,figsize=(13.6,5.7))
    header(fig,'04    两路权重怎样分配，注入的特征有多强？','第 8 轮  /  每个单元为该次训练在 15 对验证图上的平均值。颜色越深表示数值越大，各图色阶独立。')
    for j,(ax,col,title) in enumerate(zip(axes,['gate_sum','gap','relative_update'],
             ['两路权重之和','两路权重的平均绝对差','注入量与基础特征的 RMS 比'])):
        tab=df.pivot(index='method',columns='seed',values=col)
        vals=tab.to_numpy()
        ax.imshow(vals,cmap='Blues',vmin=0,vmax=max(.01,vals.max()*1.14),aspect='auto')
        ax.set(yticks=range(5),yticklabels=tab.index,xticks=range(len(tab.columns)),xticklabels=['种子 '+str(i) for i in tab.columns],title=title)
        ax.tick_params(pad=8)
        for (r,c),val in np.ndenumerate(vals):
            ax.text(c,r,f'{val:.3f}',color='white' if val>.68*vals.max() else ink,ha='center',va='center',weight='bold')
    fig.subplots_adjust(left=.055,right=.978,top=.715,bottom=.19,wspace=.25)
    footer(fig,'F5 两路权重始终相等。RMS 比在加法融合后、前馈网络前计算。权重之和为 1 并不保证各组注入量相同。')
    save(fig,out,'04_gates')

def scenes(eff,out):
    pairs=[f'pair{i}' for i in range(1,16)]
    cols=['F2-F1','F4-F3','F4-F2','F4-F5','F4-F0']
    m=eff.pivot_table(index='contrast',columns='pair',values='Qabf').loc[cols,pairs]*1000
    a=m.to_numpy()
    import matplotlib.colors as mc
    cmap=mc.LinearSegmentedColormap.from_list('gain',[orange,'#FAFAF8',teal])
    vmax=max(.01,np.percentile(abs(a),95))
    fig,ax=plt.subplots(figsize=(13.6,5.6))
    header(fig,'05    平均提升是否由少数场景推动？','每格为同一验证图像对的跨种子平均 ΔQabf × 1,000。青绿色表示提升，橙色表示下降。')
    ax.imshow(a,aspect='auto',cmap=cmap,vmin=-vmax,vmax=vmax)
    ax.set(yticks=range(5),yticklabels=cols,xticks=range(15),xticklabels=range(1,16),xlabel='验证图像对编号')
    for (r,c),val in np.ndenumerate(a):
        ax.text(c,r,f'{val:+.2f}',ha='center',va='center',color='white' if abs(val)>.68*vmax else ink,size=9.2,weight='bold')
    ax.tick_params(pad=8)
    fig.subplots_adjust(left=.078,right=.98,top=.758,bottom=.225)
    footer(fig,'以绝对差的第 95 百分位作为色阶上限，格中保留实际数值。先看 F4−F5，再看 F4−F0。')
    save(fig,out,'05_scenes')

def examples(root,eff,out):
    scores=eff[eff.contrast=='F4-F5'].groupby('pair').Qabf.mean().sort_values()
    chosen=scores.iloc[[-1,7,0]]
    fig,axes=plt.subplots(3,7,figsize=(15.4,7.95))
    header(fig,'06    同一残差结构中，学习竞争与固定各半有何差异？','按 F4−F5 跨种子平均 ΔQabf 选出最高、中位和最低三例。仅展示种子 42、第 8 轮的输出。')
    for i,(pair,value) in enumerate(chosen.items()):
        def im(tag,file):
            return np.asarray(Image.open(root/'last'/'s42'/tag/pair/(file+'.png'))).astype(float)/255
        a,b=im('F0','sourceA'),im('F0','sourceB')
        l,f=im('F5','fused'),im('F4','fused')
        delta=np.abs(f-l).mean(axis=2)
        for j,(data,caption) in enumerate(zip([a,b,l,f,im('F4','q1'),im('F4','mask'),delta],
                                ['源图 A','源图 B','F5 固定各半','F4 学习竞争','F4 权重 C1','F4 决策图 W','输出绝对差 × 8'])):
            ax=axes[i,j]
            if j==6:
                ax.imshow(data*8,cmap='inferno',vmin=0,vmax=1,interpolation='nearest')
            elif j>3:
                ax.imshow(data,cmap='viridis',vmin=0,vmax=1,interpolation='nearest')
            else:
                ax.imshow(data)
            if i==0:
                ax.set_title(caption,size=11)
            if j==0:
                ax.text(-.055,.5,f'{pair}\n{value*1000:+.3f}',transform=ax.transAxes,ha='right',va='center',size=10.8,weight='bold')
            ax.axis('off')
    fig.subplots_adjust(left=.075,right=.988,top=.772,bottom=.086,wspace=.045,hspace=.065)
    footer(fig,'左侧数值为三种子的 ΔQabf × 1,000。C1、W 均从紫色 0 到黄色 1。差异图为 RGB 平均绝对差放大 8 倍并截断到 1，亮处只表示输出不同。')
    save(fig,out,'06_cases')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--subset',default='')
    args=p.parse_args()
    base=args.root/'validation'
    folder=args.root/'report'/'figures'
    if args.subset:
        folder=args.root/'preview'/args.subset
    def read(name,when='last'):
        return pd.read_csv(base/when/args.subset/(name+'.csv'))
    losses(read('training'),folder)
    levels(read('by_seed'),folder)
    changes({'固定第 8 轮':read('effects_by_seed'),'验证损失最低':read('effects_by_seed','best')},folder)
    gates(read('by_seed'),folder)
    scenes(read('paired_effects'),folder)
    examples(base,read('paired_effects'),folder)
    print('Figures saved to',folder)


if __name__=='__main__':
    main()
