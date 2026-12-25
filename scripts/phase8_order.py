"""Post-hoc order sensitivity from saved PNGs, with no new model selection."""
import numpy as np
from PIL import Image
import pandas as pd
from phase8_figures import ROOT,header,finish,plt,ink
from phase8_summary import edge_scores
import cv2

def main():
    out=ROOT/'report'
    rows=[]
    for k in ('last','common','extra'):
        for r in pd.read_csv(out/k/'per_pair.csv').itertuples():
            here=ROOT/r.selection/f's{r.seed}'
            def img(tag,key):
                with Image.open(here/tag/r.pair/(key+'.png')) as im:return np.asarray(im)
            a,b=img('L00','sourceA'),img('L00','sourceB')
            y,z=img(r.method,'fused'),img(r.method,'fused_swap')
            def gray(a):return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype(float)
            assert abs(edge_scores(gray(b),gray(a),gray(z))[0]-r.swap_Q)<1e-9
            d=abs(a.astype(float)-b).mean(-1)
            err=abs(y.astype(float)-z).mean(-1)
            w=img(r.method,'mask')>=128
            rev=img(r.method,'mask_swap')>=128
            diff=(w==rev)
            assert abs(diff.mean()-r.flip_rate)<1e-6
            row=dict(split=k,seed=r.seed,method=r.method,pair=r.pair,Qabf=r.Qabf,swap_Q=r.swap_Q,delta=r.swap_Q-r.Qabf,
                     flip=diff.mean(),error=err.mean()/255)
            for margin in (5,10,20):
                mask=d>=margin
                row[f'area{margin}']=mask.mean()
                row[f'disagree{margin}']=diff[mask].mean() if mask.any() else np.nan
            rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(out/'order_pairs.csv',encoding='utf-8-sig',index=False)
    tab=df.groupby(['split','method']).mean(numeric_only=True).drop(columns='seed')
    tab.to_csv(out/'order_summary.csv',encoding='utf-8-sig')
    print(tab[['delta','flip','area10','disagree5','disagree10','disagree20']].round(5).to_string())
    sub=df[(df.split=='last')&(df.method=='L11')]
    mean=sub.groupby('pair').delta.mean()
    p=mean.idxmin()
    t=sub[sub.pair==p]
    seed=int(t.loc[(t.delta-mean.loc[p]).abs().idxmin(),'seed'])
    fig,axes=plt.subplots(2,5,figsize=(14.6,7.7))
    header(fig,'09    两张源图交换位置后，融合结果能保持一致吗？',
        f'L11，{p}，种子 {seed}。按末轮平均 Qabf 降幅最大选场景，再选最接近该平均差的一次训练。')
    for i,(sel,lab) in enumerate([('last','第 8 轮'),('common','共同选模')]):
        def get(key):
            with Image.open(ROOT/sel/f's{seed}'/'L11'/p/(key+'.png')) as f:return np.asarray(f,dtype=float)/255.
        f,g=get('fused'),get('fused_swap')
        for j,x in enumerate([get('mask'),1-get('mask_swap'),f,g,abs(f-g).mean(-1)*8]):
            ax=axes[i,j]
            ax.imshow(x,cmap='inferno' if j==4 else 'viridis',interpolation='nearest',vmin=0,vmax=1)
            ax.axis('off')
            if not i:ax.set_title(['原次序 W','交换后 1 − W','原次序融合','交换后融合','绝对差 × 8'][j])
            if not j:ax.text(-.05,.5,lab,ha='right',va='center',transform=ax.transAxes,weight='bold')
    fig.subplots_adjust(top=.758,bottom=.105,left=.082,right=.987,hspace=.05,wspace=.04)
    finish(fig,out/'figures','09_order','前两列已对齐回同一物理源，黄色均指向原图 A。末列为放大后的 RGB 平均绝对差，不代表真值误差。')
    print(p,seed,mean.loc[p])
if __name__=='__main__':
    main()
