"""Render paired Phase 6 figures using saved outputs only."""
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
from phase6_train import ROOT, GROUPS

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
    header(fig,'01    空间分支、通道分支与边界提示各有什么影响？',
           '固定第 8 轮   /   空心圆为各随机种子的 15 对图像均值，菱形为种子均值。B6 的训练稳定性另见图 08。')
    names=['B0    关闭','B1    仅通道','B2    仅空间','B3    原版','B4    全 1 提示','B5    平移提示']
    tab=tab[tab.method!='B6']
    for j,(ax,col,scl,title) in enumerate(zip(axes,['Qabf','Nabf'],[1,1e4],['Qabf    越靠右越好','Nabf  × 10,000    越靠左越好'])):
        grid(ax,'x')
        for i,((tag,df),color) in enumerate(zip(tab.groupby('method'),pal)):
            vals=df[col].to_numpy()*scl
            ax.plot([vals.min(),vals.max()],[i,i],c=color,lw=1.7)
            ax.scatter(vals,[i]*len(vals),s=53,fc='white',ec=color,lw=1.4,zorder=3)
            ax.scatter(vals.mean(),i,c=color,marker='D',ec='white',s=70,lw=.7,zorder=4)
            ax.text(1.01,i,f'{vals.mean():.6f}' if not j else f'{vals.mean():.3f}',
                    color=color,va='center',transform=ax.get_yaxis_transform(),weight='bold',size=10)
        ax.set(ylim=(5.55,-.55),yticks=range(6),yticklabels=names if not j else list(GROUPS)[:6],title=title)
        ax.margins(x=.065)
    fig.subplots_adjust(left=.175,right=.925,top=.727,bottom=.18,wspace=.465)
    finish(fig,out,'01_levels','B3、B4、B5 共用相同的网络结构，只改变输入空间门控的提示图。B0 到 B3 用于区分空间与通道分支。')


def effects(frames,out):
    names=['B3-B4','B3-B5','B3-B0','B2-B0','B1-B0','B3-B2','B3-B1','interaction']
    labels=['B3 − B4    真实与全 1 提示','B3 − B5    真实与平移提示','B3 − B0    完整模块',
            'B2 − B0    仅空间','B1 − B0    仅通道','B3 − B2    在空间分支上加通道','B3 − B1    在通道分支上加空间','空间与通道交互项']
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
    finish(fig,out,'02_paired','第一行是主比较。第二行检验空间对齐，第三行检验整个模块。两个选模规则共用同一批训练，不能把它们当作独立重复。')


def scenes(tabs,out):
    fig,axes=plt.subplots(2,1,figsize=(13.5,8.2),gridspec_kw={'height_ratios':[4,4]})
    header(fig,'03    改变边界引导后，哪些场景的边缘保留变好了？',
           '第 8 轮   /   逐场景平均 ΔQabf × 1,000。青绿代表提高，橙色代表降低。下图只用于补充检查。')
    cmap=LinearSegmentedColormap.from_list('gains',[orange,'#F8FAFA',teal])
    tables=[]
    for i,t in enumerate(tabs):
        names=['B3-B4','B3-B5','B3-B0','B2-B0']
        ids=[f'pair{k}' for k in range(1,16)] if not i else [f'extra{k}' for k in range(1,5)]
        tables.append(t.pivot(index='contrast',columns='scene',values='Qabf').loc[names,ids].to_numpy()*1000)
    vmax=max(.01,np.percentile(abs(np.concatenate([a.ravel() for a in tables])),95))
    for i,(ax,vals) in enumerate(zip(axes,tables)):
        labels=range(1,16) if not i else ['21 / 22','23 / 24','25 / 26','27 / 28']
        ax.imshow(vals,aspect='auto',cmap=cmap,vmin=-vmax,vmax=vmax)
        ax.set(yticks=range(len(vals)),yticklabels=['B3 − B4','B3 − B5','B3 − B0','B2 − B0'][:len(vals)],
               xticks=range(vals.shape[1]),xticklabels=labels)
        ax.set_title('主验证集   ·   图像对编号' if not i else '补充场景   ·   每两个相似版本合并为一个场景',loc='left',size=12)
        ax.tick_params(pad=7)
        for (r,c),v in np.ndenumerate(vals):
            ax.text(c,r,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>.68*vmax else ink,weight='bold',size=9.5)
    fig.subplots_adjust(left=.103,right=.975,bottom=.145,top=.733,hspace=.57)
    finish(fig,out,'03_scenes','两图共用色阶，上限取绝对差的第 95 百分位。补充场景与主验证集分开统计。')


def cases(root,df,out):
    a=df[df.contrast=='B3-B4'].sort_values('Qabf').iloc[[14,7,0]]
    fig,axes=plt.subplots(3,7,figsize=(15.5,8.2))
    header(fig,'04    从图像回查 B3 和 B4 的差异',
           '按第 8 轮同图平均差选取最高、中位和最低案例，每行展示最接近该图平均差的一次训练。')
    raw=pd.read_csv(out.parent/'last/paired_effects.csv')
    for i,row in enumerate(a.itertuples()):
        x=raw.loc[(raw.scene==row.scene)&(raw.contrast=='B3-B4')]
        seed=int(x.loc[(x.Qabf-row.Qabf).abs().idxmin(),'seed'])
        def img(tag,name):
            p=root/'last'/f's{seed}'/tag/row.scene/(name+'.png')
            return np.asarray(Image.open(p),dtype=float)/255
        f,g=img('B4','fused'),img('B3','fused')
        data=[img('B0','sourceA'),img('B0','sourceB'),f,g,img('B4','mask'),img('B3','mask'),np.abs(f-g).mean(2)*8]
        for j,(values,label) in enumerate(zip(data,['源图 A','源图 B','B4  融合','B3  融合','B4  决策图','B3  决策图','绝对差 × 8'])):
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


def scales(report,out):
    data=pd.read_csv(report/'last/summary.csv').set_index('method')
    fig,axes=plt.subplots(1,2,figsize=(13.3,6.4))
    header(fig,'06    通道权重和实际特征幅度有何区别？',
        '固定第 8 轮   /   左图记录通道乘数的均值，右图比较细化模块输出和输入的均方根。三个尺度按解码顺序排列。')
    for i,ax in enumerate(axes):
        metric=['channel','ratio'][i]
        grid(ax)
        ax.axhline(1,c='#87949B',ls='--',lw=1.2)
        for tag in (['B1','B3','B4','B5','B6'] if i==0 else ['B1','B2','B3','B4','B5','B6']):
            ar=data.loc[tag,[f'dec{k}_{metric}' for k in [3,2,1]]].values
            ax.plot(range(3),ar,color=pal[int(tag[1])],lw=2.,marker='o',ms=6,label=tag)
        ax.set(title=['平均通道乘数','输出 RMS / 输入 RMS'][i],xticks=range(3),xticklabels=['dec3    64','dec2    128','dec1    256'],ylim=(0,None))
    fig.subplots_adjust(top=.718,bottom=.244,left=.072,right=.978,wspace=.24)
    fig.legend(*axes[1].get_legend_handles_labels(),loc='lower center',ncol=6,frameon=False,bbox_to_anchor=(.5,.062))
    finish(fig,out,'06_scales','横轴数字为特征图边长。B2 没有通道分支。不同通道的能量不同，平均乘数与实际幅度比不必相等。')


def directions(root,report,out):
    summ=pd.read_csv(report/'last/scene_effects.csv')
    chosen=summ[summ.contrast=='B3-B4'].sort_values('Qabf').iloc[[14,7,0]]
    ef=pd.read_csv(report/'last/paired_effects.csv')
    records=[]
    fig,axes=plt.subplots(3,8,figsize=(16.8,7.8))
    header(fig,'07    从梯度差到最终的像素选择',
        '与图 04 使用相同样例。前两列是两张源图，随后依次是原始提示、三个分辨率的实际门控、最终决策图和融合结果。')
    titles=['源 A','源 B','梯度差 B','dec3   64','dec2   128','dec1   256','决策图 W','B3 融合']
    for i,row in enumerate(chosen.itertuples()):
        subset=ef[(ef.contrast=='B3-B4')&(ef.scene==row.scene)]
        item=subset.loc[(subset.Qabf-row.Qabf).abs().idxmin()]
        seed=int(item.seed)
        records.append(dict(pair=row.scene,seed=seed,mean=row.Qabf,shown=item.Qabf))
        for j,k in enumerate(['sourceA','sourceB','B','dec3_bg','dec2_bg','dec1_bg','mask','fused']):
            path=root/'last'/f's{seed}'/('B0' if j<=1 else 'B3')/row.scene/(k+'.png')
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


def stability(report,out):
    df=pd.read_csv(report/'training.csv')
    scores=pd.read_csv(report/'last/by_seed.csv')
    audit=pd.read_csv(report/'audit.csv')
    fig,axes=plt.subplots(1,2,figsize=(13,6.6))
    header(fig,'08    放大通道乘数后，是否仍在学习选源？',
        'B3 为原版，B6 将每一级的通道乘数改为两倍 Sigmoid。左图保留每次训练，右图每个点是一对验证图像。')
    grid(axes[0])
    grid(axes[1])
    seeds=sorted(df.seed.unique())
    for n,seed in enumerate(seeds):
        for j,t in enumerate(['B3','B6']):
            p=df[(df.seed==seed)&(df.method==t)]
            c=[berry,'#C35021'][j]
            axes[0].plot(p.epoch,p.val_loss,lw=1.7,ls=['-','--',':'][n],label=f'{t}   {seed}',color=c)
            r=audit[(audit.seed==seed)&(audit.method==t)&(audit.selection=='last')&(audit.split=='main')]
            pos=2*n+j
            extreme=((r.mask_mean<.001)|(r.mask_mean>.999)).sum()
            axes[1].scatter(pos+np.linspace(-.15,.15,len(r)),r.mask_mean,s=25,color=c,alpha=.8)
            axes[1].text(pos,1.09,f'{extreme}/15',ha='center',color=c,fontsize=10,weight='bold')
    axes[0].set(title='验证损失',xticks=range(1,9),xlabel='轮次')
    axes[0].legend(frameon=False,ncol=2,fontsize=9,loc='best')
    axes[1].set(title='第 8 轮决策图均值与极端选源次数',ylim=(-.07,1.18),yticks=[0,.25,.5,.75,1],
        xticks=range(len(seeds)*2),xticklabels=[f'{t}\n种子 {k}' for k in seeds for t in ['B3','B6']])
    fig.subplots_adjust(left=.075,right=.978,top=.725,bottom=.21,wspace=.26)
    finish(fig,out,'08_gain','决策图均值接近 0 表示几乎全选 B，接近 1 表示几乎全选 A。上方统计均值低于 0.001 或高于 0.999 的次数。此阈值仅用于筛查。')


def priors(report,out):
    df=pd.read_csv(report/'prior_by_seed.csv')
    fig,axes=plt.subplots(1,2,figsize=(13,6.2),sharey=True)
    header(fig,'09    换用结构先验后，原版 BGDA 的效果是否改变？',
        '纵轴为开启与关闭 BGDA 的 Qabf 差值乘 1,000。左端为第二阶段 A9 − A8，右端为本轮 B3 − B0。其余配置、场景和共享初始化已核对。')
    for ax,which,title in zip(axes,['last','best'],['固定第 8 轮','验证损失最低']):
        grid(ax)
        p=df[df.selection==which]
        ax.axhline(0,c='#62788A',lw=1)
        for v,c in zip(p.itertuples(),['#7392CB','#CB8652','#64A796']):
            ax.plot([0,1],[v.old_Q*1000,v.new_Q*1000],color=c,marker='o',label=f'种子 {v.seed}',lw=1.6)
        ax.plot([0,1],[p.old_Q.mean()*1000,p.new_Q.mean()*1000],lw=3,marker='D',ms=7,color=ink,label='种子均值')
        ax.set(xticks=[0,1],xticklabels=['语义增强 P3','结构幂变换 P2'],xlim=(-.15,1.15),title=title)
    fig.subplots_adjust(left=.08,right=.978,top=.716,bottom=.23,wspace=.17)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.057))
    finish(fig,out,'09_prior','点在零线上方表示开启 BGDA 后提高。线向上只说明换先验后差值变大，两个端点仍可能都低于零。')



def curves(df,out):
    fig,axes=plt.subplots(1,2,figsize=(12.9,6))
    header(fig,'05    训练损失与验证损失','相同损失定义下的七组曲线。折线为各随机种子的均值，浅色区域为 ±1 个样本标准差。')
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
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=7,frameon=False,bbox_to_anchor=(.5,.058))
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
    scales(report,out)
    directions(root,report,out)
    stability(report,out)
    priors(report,out)
    print('Saved figures to',out)
