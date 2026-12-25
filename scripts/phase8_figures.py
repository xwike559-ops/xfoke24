"""Render paired Phase 8 figures using saved outputs only."""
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
from phase8_train import ROOT, GROUPS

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
    header(fig,'01    决策图二值化和平滑约束能改善融合吗？',
           '固定第 8 轮   /   空心圆为各随机种子的 15 对图像均值，菱形为种子均值。同组共用一种颜色。')
    names=['L00    无正则','L01    仅 TV','L10    仅二值','L11    两项都有']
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
    finish(fig,out,'01_levels','L 后第一位代表二值化开关，第二位代表 TV 开关。四组均保留图像细节约束与软目标 SSIM，固定同样的 B2 网络。')


def effects(frames,out):
    names=['L11-L01','L11-L10','L10-L00','L01-L00','L11-L00','interaction','binary_main','tv_main']
    labels=['L11 − L01    有 TV 时加二值','L11 − L10    有二值时加 TV','L10 − L00    只加二值','L01 − L00    只加 TV',
            'L11 − L00    同时加两项','二值与 TV 的交互项','二值化平均效应','TV 平均效应']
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
    finish(fig,out,'02_paired','前两行是主要比较。共同选模只使用验证图像损失，排除了两项正则。每种选择来自同一批训练。')


def scenes(tabs,out):
    fig,axes=plt.subplots(2,1,figsize=(13.5,8.2),gridspec_kw={'height_ratios':[4,4]})
    header(fig,'03    加入决策图约束，哪些场景的边缘保留变好了？',
           '第 8 轮   /   逐场景平均 ΔQabf × 1,000。青绿代表提高，橙色代表降低。下图只用于补充检查。')
    cmap=LinearSegmentedColormap.from_list('gains',[orange,'#F8FAFA',teal])
    tables=[]
    for i,t in enumerate(tabs):
        names=['L11-L01','L11-L10','L10-L00','L01-L00']
        ids=[f'pair{k}' for k in range(1,16)] if not i else [f'extra{k}' for k in range(1,5)]
        tables.append(t.pivot(index='contrast',columns='scene',values='Qabf').loc[names,ids].to_numpy()*1000)
    vmax=max(.01,np.percentile(abs(np.concatenate([a.ravel() for a in tables])),95))
    for i,(ax,vals) in enumerate(zip(axes,tables)):
        labels=range(1,16) if not i else ['21 / 22','23 / 24','25 / 26','27 / 28']
        ax.imshow(vals,aspect='auto',cmap=cmap,vmin=-vmax,vmax=vmax)
        ax.set(yticks=range(len(vals)),yticklabels=['L11 − L01','L11 − L10','L10 − L00','L01 − L00'][:len(vals)],
               xticks=range(vals.shape[1]),xticklabels=labels)
        ax.set_title('主验证集   ·   图像对编号' if not i else '补充场景   ·   每两个相似版本合并为一个场景',loc='left',size=12)
        ax.tick_params(pad=7)
        for (r,c),v in np.ndenumerate(vals):
            ax.text(c,r,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>.68*vmax else ink,weight='bold',size=9.5)
    fig.subplots_adjust(left=.124,right=.975,bottom=.145,top=.733,hspace=.57)
    finish(fig,out,'03_scenes','两图共用色阶，上限取绝对差的第 95 百分位。补充场景与主验证集分开统计。')


TAGS=list(GROUPS)
def curves(df,out):
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    header(fig,'04    同一把尺子看训练曲线','训练与验证统一使用两项图像损失。下排显示未乘系数的验证正则量，越低代表越靠近二值或越平滑。')
    for ax,col,title in zip(axes.ravel(),['common_train','common_val','val_binary','val_tv'],['训练图像损失','验证图像损失','决策图模糊度','决策图 TV']):
        grid(ax)
        for tag,c in zip(TAGS,pal):
            g=df[df.method==tag].groupby('epoch')[col]
            m=g.mean().to_numpy()
            sd=g.std().fillna(0).to_numpy()
            ax.plot(range(1,9),m,'-o',lw=1.8,ms=4,c=c,label=tag)
            ax.fill_between(range(1,9),np.maximum(m-sd,0),m+sd,color=c,alpha=.085,lw=0)
        ax.set(title=title,xticks=range(1,9))
    fig.subplots_adjust(top=.79,bottom=.17,left=.098,right=.975,hspace=.45,wspace=.25)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.061))
    finish(fig,out,'04_learning','横轴为轮次。阴影为种子之间的一个样本标准差，下界截到 0。下方两项不能单独衡量融合质量。')

def behavior(tabs,out):
    fig,axes=plt.subplots(2,3,figsize=(14,9.3))
    header(fig,'05    决策图变平滑时，选源是否更稳定？','蓝色为第 8 轮，橙色为共同选模。各行四组从左至右均为 L00、L01、L10、L11。每个小点为一个种子，横杠为均值。')
    for ax,(k,title) in zip(axes.flat,[('mask_ambiguity','模糊度'),('mask_tv','TV'),('tiny_fraction','小连通域像素占比'),('flat_tv','低纹理区 TV'),('mask_swap_mae','交换后的选源偏差'),('swap_mae','交换后的输出偏差')]):
        grid(ax)
        for j,(tab,c) in enumerate(zip(tabs,[blue,orange])):
            for i,tag in enumerate(TAGS):
                x=i+.22*(j-.5)
                vals=tab[tab.method==tag][k].to_numpy()*1000
                ax.scatter(x+np.linspace(-.044,.044,len(vals)),vals,ec=c,fc='white',s=40,lw=1.3)
                ax.plot([x-.089,x+.089],[vals.mean()]*2,c=c,lw=2.7)
        ax.set(xticks=range(4),xticklabels=TAGS,title=title,ylim=(0,None))
    fig.subplots_adjust(top=.79,bottom=.125,left=.073,right=.979,hspace=.44,wspace=.29)
    finish(fig,out,'05_behavior','全部纵轴乘以 1,000。小连通域按二值图 8 邻域、面积不超过 16 像素统计。低纹理区由两源局部方差的较大值筛选。')

def getim(root,seed,pair,tag,key,sel='last'):
    p=root/sel/f's{seed}'/tag/pair/(key+'.png')
    with Image.open(p) as im:return np.array(im)/255.

def detail(root,out):
    # Choose the wire mesh from phase 7 and a low texture crop using sources only.
    seed=45
    pair='pair5'
    def src(tag,key,pair=pair):
        return getim(root,seed,pair,tag,key)
    def argtile(im,hi):
        cand=[(float(im[y:y+80,x:x+80].mean()),y,x) for y in range(8,169,8) for x in range(8,169,8)]
        return (max if hi else min)(cand)
    _,y,x=argtile(src('L00','B'),True)
    areas=[]
    import cv2
    for n in range(1,16):
        p=f'pair{n}'
        def var(k):
            a=cv2.cvtColor((src('L00',k,p)*255).round().astype('uint8'),cv2.COLOR_RGB2GRAY).astype(float)
            return cv2.GaussianBlur(a*a,(7,7),1.5)-cv2.GaussianBlur(a,(7,7),1.5)**2
        v,r,c=argtile(np.maximum(var('sourceA'),var('sourceB')),False)
        areas.append((v,p,r,c))
    _,flat,r,c=min(areas)
    records=[]
    fig,axes=plt.subplots(4,6,figsize=(14.4,10.5))
    header(fig,'06    细网格与低纹理区域放大对照','固定第 8 轮、种子 45。按两幅源图预选 80 × 80 像素裁剪框。上两行为网格，下两行为低纹理区域。')
    for i,(p,u,v) in enumerate([(pair,y,x),(flat,r,c)]):
        records.append(dict(pair=p,seed=seed,y=u,x=v,size=80))
        for j,(tag,key) in enumerate([('L00','sourceA'),('L00','sourceB')]+[(t,'fused') for t in TAGS]):
            for k in range(2):
                a=src(tag,key if not k or j<2 else 'mask',p)
                ax=axes[2*i+k,j]
                if j<2 and k:
                    ax.imshow(a)
                    ax.add_patch(plt.Rectangle((v,u),80,80,fill=False,ec='#ffeb32',lw=1.7))
                else:ax.imshow(a[u:u+80,v:v+80],interpolation='nearest',cmap='viridis',vmin=0,vmax=1)
                ax.axis('off')
                if i==0 and k==0:ax.set_title(['源图 A','源图 B',*TAGS][j])
                if j==0:ax.text(-.07,.5,p+'\n'+('位置 / W' if k else '局部'),transform=ax.transAxes,ha='right',va='center',size=11,weight='bold')
    fig.subplots_adjust(top=.795,bottom=.083,left=.077,right=.988,wspace=.04,hspace=.065)
    pd.DataFrame(records).to_csv(out.parent/'crops.csv',index=False,encoding='utf-8-sig')
    finish(fig,out,'06_crops','第一、三行对比源图与融合图。第二、四行左侧方框定位，右侧为各组的决策图，紫色偏向源 B，黄色偏向源 A。')

def failure(root,out):
    p,seed='pair15',45
    fig,axes=plt.subplots(4,6,figsize=(14.4,10.6))
    header(fig,'07    当融合结果与一张源图完全相同时','pair15，种子 45。L11 在第 8 轮的 8 位融合图与源 B 完全一致。下方逐行展示相同输入的四个配置。')
    for i,t in enumerate(TAGS):
        for j,(k,sel) in enumerate([('sourceA','last'),('sourceB','last'),('mask','last'),('fused','last'),('mask','common'),('fused','common')]):
            ax=axes[i,j]
            im=getim(root,seed,p,'L00' if j<2 else t,k,sel)
            ax.imshow(im,interpolation='nearest',cmap='viridis',vmin=0,vmax=1)
            ax.axis('off')
            if not i: ax.set_title(['源 A','源 B','第 8 轮 W','第 8 轮融合','共同选模 W','共同选模融合'][j],size=11)
            if not j: ax.text(-.09,.5,t,transform=ax.transAxes,ha='right',va='center',weight='bold')
    fig.subplots_adjust(top=.79,bottom=.09,left=.065,right=.985,wspace=.045,hspace=.06)
    finish(fig,out,'07_failure','紫色接近 0，表示偏向 B。各组的共同选模轮次可不同。完全复制的结果保留在主表，未定义的 SCD 单独标记。')

def examples(root,out):
    df=pd.read_csv(out.parent/'last/scene_effects.csv')
    raw=pd.read_csv(out.parent/'last/paired_effects.csv')
    cases=[]
    fig,axes=plt.subplots(4,7,figsize=(16,10.7))
    header(fig,'08    二值化与平滑分别在哪些图上起作用？','固定第 8 轮。上两行在仅有 TV 时加入二值化，下两行在仅有二值化时加入 TV。每项均取场景均值最高与最低的案例。')
    for n,tag in enumerate(['L01','L10']):
        key='L11-'+tag
        for r,row in enumerate(df[df.contrast==key].sort_values('Qabf').iloc[[-1,0]].itertuples()):
            d=raw[(raw.contrast==key)&(raw.scene==row.scene)]
            item=d.loc[(d.Qabf-row.Qabf).abs().idxmin()]
            p,s=row.scene,int(item.seed)
            cases.append(dict(pair=p,seed=s,contrast=key,mean=row.Qabf,shown=item.Qabf))
            def im(t,k):return getim(root,s,p,t,k)
            x,y=im(tag,'fused'),im('L11','fused')
            i=2*n+r
            for j,m in enumerate([im('L00','sourceA'),im('L00','sourceB'),x,y,im(tag,'mask'),im('L11','mask'),np.mean(abs(x-y),axis=2)*8]):
                ax=axes[i,j]
                ax.imshow(m,vmin=0,vmax=1,interpolation='nearest',cmap='inferno' if j==6 else 'viridis')
                ax.axis('off')
                if not j:ax.text(-.08,.5,f'{key}\n{p}   s{s}\n{row.Qabf*1000:+.3f}',transform=ax.transAxes,ha='right',va='center',size=10,weight='bold')
                if not i:ax.set_title(['源 A','源 B','对照融合','L11 融合','对照 W','L11 W','绝对差 × 8'][j],size=11)
    pd.DataFrame(cases).to_csv(out.parent/'shown_cases.csv',index=False,encoding='utf-8-sig')
    fig.subplots_adjust(top=.791,bottom=.087,left=.092,right=.985,wspace=.04,hspace=.065)
    finish(fig,out,'08_examples','左侧标场景平均 ΔQabf × 1,000，每行使用最接近该均值的种子。绝对差表示输出不同，不表示谁更准确。')

def main():
    report=ROOT/'report'
    out=report/'figures'
    def get(k):return pd.read_csv(report/(k+'.csv'))
    levels(get('last/by_seed'),out)
    effects({'固定第 8 轮':get('last/effects_by_seed'),'共同图像损失选模':get('common/effects_by_seed')},out)
    scenes([get('last/scene_effects'),get('extra/scene_effects')],out)
    curves(get('training'),out)
    behavior([get('last/by_seed'),get('common/by_seed')],out)
    detail(ROOT,out)
    failure(ROOT,out)
    examples(ROOT,out)
    print('Saved 8 figures in',out)

if __name__=='__main__':
    main()
