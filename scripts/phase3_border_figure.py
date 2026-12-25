"""Render post-hoc prior diagnostics after phase3_probe and phase3_diagnostics."""
from phase3_figures import plt,np,pd,header,finish,grid,ROOT,blue,teal,berry,orange,light

def main():
    report=ROOT/'report'
    border=pd.read_csv(report/'border.csv')
    probe=pd.read_csv(report/'inference_probe.csv')
    fig,axes=plt.subplots(1,2,figsize=(13,6.3))
    header(fig,'07    最外一圈像素如何改变内部的先验强度？',
        '左图读取 15 个场景的先验图。右图仅更换 P3 的输入先验，冻结第 8 轮的所有权重。两项检查都在主实验完成后进行。')
    ax=axes[0]
    grid(ax)
    idx=np.arange(1,16)
    for key,c,sym,label in [('p2_inside',orange,'o','结构 + 幂变换'),('p3_inside',berry,'s','原始 P3'),
                            ('frame_neutral_inside',teal,'^','取消外框增强')]:
        ax.plot(idx,border[key],color=c,marker=sym,label=label,lw=1.1,ms=5.5)
    ax.set(xticks=idx,title='先验均值  /  仅统计内部 254 × 254 像素',xlabel='场景编号')
    ax.legend(frameon=False,ncol=3,fontsize=9.6,loc='lower center',bbox_to_anchor=(.5,-.34))
    ax=axes[1]
    grid(ax)
    ax.axhline(0,color='#7C8F9E')
    tab=probe.groupby('seed')[['no_frame_boost_dQ','structure_only_dQ']].mean()*1000
    x=np.arange(3)
    for j,(col,c,label) in enumerate(zip(tab.columns,[teal,orange],['取消外框增强','换成 P2 先验'])):
        ax.bar(x+(j-.5)*.32,tab[col],width=.29,color=c,label=label)
    ax.set(xticks=x,xticklabels=['种子 '+str(k) for k in tab.index],title='相对原始 P3 的平均 ΔQabf × 1,000')
    ax.legend(frameon=False,ncol=2,fontsize=9.6,loc='lower center',bbox_to_anchor=(.5,-.34))
    fig.subplots_adjust(left=.073,right=.975,bottom=.275,top=.73,wspace=.25)
    finish(fig,report/'figures','07_border','取消外框增强仅将最外 1 像素的语义系数置零，再做整图归一化。右图反映既有权重对先验的敏感性，改动后重新训练的结果仍未知。')

if __name__=='__main__':
    main()
