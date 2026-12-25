"""Render paired Phase 7 figures using saved outputs only."""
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
from phase7_train import ROOT, GROUPS

for f in ['msyh.ttc','msyhbd.ttc']:
    p=Path('C:/Windows/Fonts')/f
    if p.exists():
        fontManager.addfont(str(p))
ink,muted,light='#122D42','#486172','#DFE7ED'
blue,orange,teal,berry='#274D9C','#B95222','#00766B','#884386'
pal=[blue,'#268DB2',orange,berry,'#6B6D27',teal,'#B82840']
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
    fig,axes=plt.subplots(1,2,figsize=(13.4,7.15))
    header(fig,'01    保留空间分支，改变提示图后效果如何？',
           '固定第 8 轮   /   空心圆为各随机种子的 15 对图像均值，菱形为种子均值。同组共用一种颜色。')
    names=['B0    关闭','B2    原始提示','BM    逐层均值','BS    半幅错位','BU    全 1 提示']
    for j,(ax,col,scl,title) in enumerate(zip(axes,['Qabf','Nabf'],[1,1e4],['Qabf    越靠右越好','Nabf  × 10,000    越靠左越好'])):
        grid(ax,'x')
        for i,((tag,df),color) in enumerate(zip(tab.groupby('method'),pal)):
            vals=df[col].to_numpy()*scl
            ax.plot([vals.min(),vals.max()],[i,i],c=color,lw=1.7)
            ax.scatter(vals,[i]*len(vals),s=53,fc='white',ec=color,lw=1.4,zorder=3)
            ax.scatter(vals.mean(),i,c=color,marker='D',ec='white',s=70,lw=.7,zorder=4)
            ax.text(1.01,i,f'{vals.mean():.6f}' if not j else f'{vals.mean():.3f}',
                    color=color,va='center',transform=ax.get_yaxis_transform(),weight='bold',size=10)
        ax.set(ylim=(4.55,-.55),yticks=range(5),yticklabels=names if not j else list(GROUPS),title=title)
        ax.margins(x=.065)
    fig.subplots_adjust(left=.175,right=.925,top=.727,bottom=.18,wspace=.465)
    finish(fig,out,'01_levels','B2、BM、BS、BU 使用同一套空间门控与增强卷积，均关闭通道注意力。B0 关闭整个细化模块。')


def effects(frames,out):
    names=['B2-BM','B2-BS','B2-BU','B2-B0','BM-B0','BS-B0','BU-B0','BM-BU']
    labels=['B2 − BM    位置与分布','B2 − BS    空间对齐','B2 − BU    外部提示',
            'B2 − B0    原始提示与关闭','BM − B0    均值与关闭','BS − B0    错位与关闭','BU − B0    全 1 与关闭','BM − BU    均值与全 1']
    fig,ax=plt.subplots(figsize=(13.5,8.6))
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
    ax.set(yticks=range(8),yticklabels=labels,ylim=(7.55,-.55))
    ax.margins(x=.045)
    ax.legend(loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.01))
    fig.subplots_adjust(left=.249,right=.915,bottom=.143,top=.765)
    finish(fig,out,'02_paired','第一行是主比较。第二行检验空间对齐，第三行检验输入全 1 的影响。两个选模规则共用同一批训练，不能把它们当作独立重复。')


def scenes(tabs,out):
    fig,axes=plt.subplots(2,1,figsize=(13.5,8.2),gridspec_kw={'height_ratios':[4,4]})
    header(fig,'03    改变边界引导后，哪些场景的边缘保留变好了？',
           '第 8 轮   /   逐场景平均 ΔQabf × 1,000。青绿代表提高，橙色代表降低。下图只用于补充检查。')
    cmap=LinearSegmentedColormap.from_list('gains',[orange,'#F8FAFA',teal])
    tables=[]
    for i,t in enumerate(tabs):
        names=['B2-BM','B2-BS','B2-BU','B2-B0']
        ids=[f'pair{k}' for k in range(1,16)] if not i else [f'extra{k}' for k in range(1,5)]
        tables.append(t.pivot(index='contrast',columns='scene',values='Qabf').loc[names,ids].to_numpy()*1000)
    vmax=max(.01,np.percentile(abs(np.concatenate([a.ravel() for a in tables])),95))
    for i,(ax,vals) in enumerate(zip(axes,tables)):
        labels=range(1,16) if not i else ['21 / 22','23 / 24','25 / 26','27 / 28']
        ax.imshow(vals,aspect='auto',cmap=cmap,vmin=-vmax,vmax=vmax)
        ax.set(yticks=range(len(vals)),yticklabels=['B2 − BM','B2 − BS','B2 − BU','B2 − B0'][:len(vals)],
               xticks=range(vals.shape[1]),xticklabels=labels)
        ax.set_title('主验证集   ·   图像对编号' if not i else '补充场景   ·   每两个相似版本合并为一个场景',loc='left',size=12)
        ax.tick_params(pad=7)
        for (r,c),v in np.ndenumerate(vals):
            ax.text(c,r,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>.68*vmax else ink,weight='bold',size=9.5)
    fig.subplots_adjust(left=.103,right=.975,bottom=.145,top=.733,hspace=.57)
    finish(fig,out,'03_scenes','两图共用色阶，上限取绝对差的第 95 百分位。补充场景与主验证集分开统计。')


def cases(root,df,out):
    a=df[df.contrast=='B2-BM'].sort_values('Qabf').iloc[[14,7,0]]
    fig,axes=plt.subplots(3,7,figsize=(15.5,8.2))
    header(fig,'04    从图像回查 B2 和 BM 的差异',
           '按第 8 轮同图平均差选取最高、中位和最低案例，每行展示最接近该图平均差的一次训练。')
    raw=pd.read_csv(out.parent/'last/paired_effects.csv')
    for i,row in enumerate(a.itertuples()):
        x=raw.loc[(raw.scene==row.scene)&(raw.contrast=='B2-BM')]
        seed=int(x.loc[(x.Qabf-row.Qabf).abs().idxmin(),'seed'])
        def img(tag,name):
            p=root/'last'/f's{seed}'/tag/row.scene/(name+'.png')
            return np.asarray(Image.open(p),dtype=float)/255
        f,g=img('BM','fused'),img('B2','fused')
        data=[img('B0','sourceA'),img('B0','sourceB'),f,g,img('BM','mask'),img('B2','mask'),np.abs(f-g).mean(2)*8]
        for j,(values,label) in enumerate(zip(data,['源图 A','源图 B','BM  融合','B2  融合','BM  决策图','B2  决策图','绝对差 × 8'])):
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


def directions(root,report,out):
    summ=pd.read_csv(report/'last/scene_effects.csv')
    chosen=summ[summ.contrast=='B2-BM'].sort_values('Qabf').iloc[[14,7,0]]
    ef=pd.read_csv(report/'last/paired_effects.csv')
    records=[]
    fig,axes=plt.subplots(3,8,figsize=(16.8,7.8))
    header(fig,'07    从梯度差到最终的像素选择',
        '与图 04 使用相同样例。前两列是两张源图，随后依次是原始提示、三个分辨率的实际门控、最终决策图和融合结果。')
    titles=['源 A','源 B','梯度差 B','dec3   64','dec2   128','dec1   256','决策图 W','B2 融合']
    for i,row in enumerate(chosen.itertuples()):
        subset=ef[(ef.contrast=='B2-BM')&(ef.scene==row.scene)]
        item=subset.loc[(subset.Qabf-row.Qabf).abs().idxmin()]
        seed=int(item.seed)
        records.append(dict(pair=row.scene,seed=seed,mean=row.Qabf,shown=item.Qabf))
        for j,k in enumerate(['sourceA','sourceB','B','dec3_bg','dec2_bg','dec1_bg','mask','fused']):
            path=root/'last'/f's{seed}'/('B0' if j<=1 else 'B2')/row.scene/(k+'.png')
            with Image.open(path) as im: v=np.asarray(im,dtype=float)/255.
            ax=axes[i,j]
            if v.ndim==3:ax.imshow(v)
            elif k=='mask':ax.imshow(v,vmin=0,vmax=1,cmap='viridis')
            else:ax.imshow(v,vmin=0,vmax=.35,cmap='magma',interpolation='nearest')
            ax.axis('off')
            if i==0:ax.set_title(titles[j],size=11)
            if j==0:ax.text(-.07,.5,f'{row.scene}\n种子 {seed}',transform=ax.transAxes,va='center',ha='right',size=11,weight='bold')
    fig.subplots_adjust(left=.072,right=.988,top=.75,bottom=.105,wspace=.045,hspace=.06)
    pd.DataFrame(records).to_csv(report/'shown_cases.csv',index=False,encoding='utf-8-sig')
    finish(fig,out,'07_maps','B 和各级 B × G 采用同一色阶，黑色为 0，浅黄色为 0.35 以上。决策图由紫到黄表示 0 到 1。门控亮度与选取哪一张源图是两个问题。')


def cues(root,report,out):
    # Use the same median-difference case as figure 04.
    row=pd.read_csv(report/'shown_cases.csv').iloc[1]
    fig,axes=plt.subplots(4,6,figsize=(13.7,9.5))
    header(fig,'06    输入恒定提示时，网络还能学到空间差异吗？',
        f'第 8 轮  /  {row.pair}，种子 {row.seed}。每行代表一次独立训练，依次看输入提示、学习门控、两者的乘积与最终决策。')
    for i,(tag,desc) in enumerate(zip(['B2','BM','BS','BU'],['真实','均值','错位','全 1'])):
        for j,(key,title) in enumerate(zip(['dec1_b','dec1_g','dec1_bg','mask','fused','B'],['提示 T','学习门控 G','有效门控 T × G','决策图 W','融合结果','原始梯度差 B'])):
            with Image.open(root/'last'/f's{row.seed}'/tag/row.pair/(key+'.png')) as im:
                v=np.asarray(im,dtype=float)/255.
            ax=axes[i,j]
            if v.ndim==3: ax.imshow(v)
            else: ax.imshow(v,cmap='viridis' if key=='mask' else 'magma',vmin=0,vmax=1,interpolation='nearest')
            ax.axis('off')
            if not i:ax.set_title(title,size=11)
            if not j:ax.text(-.09,.5,tag+'\n'+desc,ha='right',va='center',transform=ax.transAxes,weight='bold')
    fig.subplots_adjust(left=.077,right=.985,top=.792,bottom=.082,wspace=.02,hspace=.055)
    finish(fig,out,'06_cues','展示 dec1 层。所有单通道图均按 0 至 1 显示。最右列是共同参照。BM 和 BU 的提示不含空间差异，学习门控仍可随位置变化。')


def regional(report,out):
    fig,axes=plt.subplots(1,2,figsize=(13.5,6.7),sharex=True)
    header(fig,'08    边缘传递的改善集中在高梯度差区域吗？',
           '区域 ΔQabf × 1,000   /   每个点是三个种子、15 个场景的平均差。正值表示该区域的边缘保留更好。')
    tags=['B2-BM','B2-BS','B2-BU','B2-B0','BM-B0','BU-B0']
    for ax,sel,title in zip(axes,['last','best'],['固定第 8 轮','验证损失最低']):
        df=pd.read_csv(report/sel/'effects.csv').set_index('contrast').loc[tags]
        grid(ax,'x')
        ax.axvline(0,color=ink,lw=1)
        for i,(tag,r) in enumerate(df.iterrows()):
            x,y=1000*r.q_highB,1000*r.q_rest
            ax.plot([x,y],[i,i],c='#91A4B2',lw=1.6)
            ax.scatter(x,i,c=teal,s=65,marker='D',label='高 B 区' if i==0 else None,zorder=3)
            ax.scatter(y,i,ec=orange,fc='white',s=53,lw=1.8,label='其余区' if i==0 else None,zorder=4)
        ax.set(yticks=range(len(tags)),yticklabels=[t.replace('-',' − ') for t in tags],ylim=(5.6,-.6),title=title)
        ax.margins(x=.09)
    fig.subplots_adjust(left=.12,right=.97,top=.723,bottom=.23,wspace=.32)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.075),ncol=2,frameon=False)
    finish(fig,out,'08_regions','剔除最外侧一圈像素。对每张图按原始梯度差取前 10%，所有组使用同一分区。高 B 区可能含纹理，不能直接等同于聚焦边界。')


def replay(report,out):
    df=pd.read_csv(report/'frozen_by_seed.csv')
    tags=['flat_mean','shift','ones','mean3','mean2','mean1']
    names=['三层均值','三层错位','三层全 1','仅 dec3 均值','仅 dec2 均值','仅 dec1 均值']
    fig,axes=plt.subplots(1,2,figsize=(13.6,7.25))
    header(fig,'09    冻结 B2 权重，只在推理时替换边界图',
           '每个点为一个种子的 15 张图平均值，菱形为种子均值。左侧为原始结果减替换结果，右侧为决策图平均绝对变化。')
    for ax,col,title in zip(axes,['real_minus_control_Q','mask_mae'],['ΔQabf × 1,000','决策图 MAE × 1,000']):
        grid(ax,'x')
        ax.axvline(0,c=ink,lw=1)
        for j,(sel,label,c) in enumerate([('last','固定第 8 轮',blue),('best','验证损失最低',orange)]):
            for i,k in enumerate(tags):
                x=df[(df.selection==sel)&(df['replace']==k)][col].to_numpy()*1000
                y=i+.14*(2*j-1)
                ax.plot([x.min(),x.max()],[y,y],c=c,lw=1.5)
                ax.scatter(x,[y]*len(x),fc='white',ec=c,s=40,zorder=3)
                ax.scatter(x.mean(),y,c=c,s=65,ec='white',marker='D',zorder=4,label=label if i==0 else None)
        ax.set(yticks=range(6),yticklabels=names,ylim=(5.6,-.6),title=title)
        ax.margins(x=.07)
    fig.subplots_adjust(left=.138,right=.967,top=.729,bottom=.23,wspace=.44)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.075),ncol=2,frameon=False)
    finish(fig,out,'09_replay','左图为正表示真实提示更好。右图越大，模型的选源权重变化越明显。冻结后的变化无法代替重新训练的效果。')

def curves(df,out):
    fig,axes=plt.subplots(1,2,figsize=(12.9,6))
    header(fig,'05    训练损失与验证损失','相同损失定义下的五组曲线。折线为各随机种子的均值，浅色区域为 ±1 个样本标准差。')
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
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.058))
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
    directions(root,report,out)
    cues(root,report,out)
    regional(report,out)
    if args.first==3: replay(report,out)
    print('Saved figures to',out)
