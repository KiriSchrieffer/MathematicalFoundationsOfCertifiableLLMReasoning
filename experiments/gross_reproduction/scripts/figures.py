"""Publication plots built exclusively from the frozen author/local tables."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json

ink='#162D44'; gray='#50677A'; teal='#00796E'; amber='#BB5417'; blue='#3760B2'; pale='#E0E8EC'
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,
                     'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':gray,
                     'xtick.color':gray,'ytick.color':gray,'text.color':ink,'axes.titlecolor':ink,
                     'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
def df(table): return pd.read_csv(f'results/official-{table}.csv')
s=df('summary')
p=df('models')
c=df('cost')
a=df('catalog')
order=[(4,64),(5,64),(10,64),(10,128),(20,64)]
keys=['4 / 64','5 / 64','10 / 64','10 / 128','20 / 64']
def frame(number,title,subtitle):
    f,ax=plt.subplots(1,2,figsize=(13.2,5.8))
    f.subplots_adjust(left=.10,right=.965,bottom=.21,top=.71,wspace=.35)
    f.text(.04,.90,'0'+str(number)+'   /   '+title,fontsize=18,weight='bold')
    f.text(.04,.833,subtitle,fontsize=10.5,color=gray)
    for x in ax: x.grid(axis='y',color=pale,lw=.75)
    return f,*ax
def save(f,file,source):
    f.text(.04,.042,source,fontsize=9,color=gray)
    f.savefig('figures/'+file+'.png',dpi=145,facecolor='white')
    plt.close(f)
def head(ax,title):
    ax.set_title(title,loc='left',pad=12,fontsize=12,weight='bold')
f,l,r=frame(1,'准确率与认证下界','每种设置使用作者提供的 151 份模型权重。左图为各模型的均值，右图将每个模型的下界除以其全域准确率。')
head(l,'五种任务的正确比例（%）')
for kind,color in [('Brute',ink),('Cubic',teal),('SubCubic',blue)]:
    y=s[s.method==kind]['mean'].to_numpy()*100
    l.plot(range(5),y,'o-',color=color,lw=2,ms=6)
    for i,u in enumerate(y):l.text(i,u+(2.1 if kind=='Brute' else -4.2),f'{u:.1f}',ha='center',color=color,fontsize=9)
l.set(xticks=range(5),xticklabels=keys,xlabel='长度 K / 词表 V',ylim=(48,107),xlim=(-.35,4.35))
l.legend(['准确率','Cubic','Sub-cubic'],loc='lower left',bbox_to_anchor=(-.03,-.31),ncol=3,frameon=False,fontsize=9)
head(r,'Max-of-4 各方法恢复的准确率（%）')
labels=['Cubic','SubCubic','LowQK','LowEU','LowBoth','QuadQK','QuadBoth']
series=[100*p[p.k==4][t]/p[p.k==4].Brute for t in labels]
r.grid(False);r.grid(axis='x',color=pale)
for i,x in enumerate(series):
    y=len(labels)-1-i
    lo,med,hi=np.percentile(x,[5,50,95])
    r.plot([lo,hi],[y,y],color='#98B7CA',lw=4,solid_capstyle='round')
    r.scatter(med,y,s=50,c=teal if i==0 else blue,zorder=3)
    r.text(hi+1,y,f'{med:.1f}',va='center',fontsize=9)
r.set(yticks=range(len(labels)),yticklabels=labels[::-1],xlim=(15,106),ylim=(-.65,6.65),xlabel='横线为第 5 至 95 百分位，点为中位数')
save(f,'coverage','来源  official-summary.csv、official-models.csv。K=4 全域穷举，其余为每模型 32,768 个均匀样本。方法族按论文规则逐模型择优。')
f,l,r=frame(2,'压缩证明的代价','左图每点为一种固定证明策略，右图比较相同权重上的低秩残差与上界。两图均使用 Max-of-4 的 151 个模型。')
head(l,'候选检查的成本与下界')
d=a[(a.k==4)&(a.id>=2)]
for label,color,marker in [('mean_query+diff',teal,'o'),('drop_average_query_per_output_logit_reasoning',amber,'^')]:
    sub=d[d.attn==label]
    l.scatter(sub.author_flops/1e6,sub['mean']*100,s=44,alpha=.77,color=color,marker=marker,edgecolors='white',lw=.5)
l.set(xlabel='作者估计的单次检查成本（百万 FLOPs）',ylabel='独立复核后的平均下界（%）',ylim=(-5,78))
l.legend(['含均值修正','去掉均值修正'],frameon=False,ncol=2,loc='upper right',fontsize=9)
head(r,'行内最大差值的实际残差与上界')
d=c[c.k==4]
bars=['qk1','qk2','qk3','qk5','qk7','eu2','eu3']
x=np.arange(len(bars))
for j,(attr,color) in enumerate([('actual',ink),('bound',amber)]):
    heights=np.array([d[t+'_'+attr].mean() for t in bars])
    r.bar(x+(j-.5)*.36,heights,.35,color=color)
    if j:
        for i,h in enumerate(heights):r.text(i+.18,h*1.10,f'{h:.1f}',ha='center',fontsize=8,color=color)
r.set(yscale='log',ylim=(1,210),xticks=x,xticklabels=['QK 1','QK 2','QK 3','QK 5','QK 7','EU 2','EU 3'],xlabel='误差策略编号，纵轴为对数刻度')
r.legend(['实际残差','计算上界'],loc='upper left',frameon=False)
save(f,'cost-error','来源  official-catalog.csv、official-cost.csv。FLOPs 不含搜索与独立检查。右图按模型先对行取最大再平均，QK 为缩放前分数，EU 为 logit。')
f,l,r=frame(3,'输入规模与逐模型偏差','同一颜色对应同一计量口径。右图仅对照相同权重与相同方法，作者扩展抽样和本地均匀样本分开处理。')
head(l,'输入空间与本机检查耗时')
x=np.log2([float(v**k) for k,v in order])
for key,clr,marker in [('cubic_s',teal,'o'),('cubic_check_s',ink,'s'),('sub_all_s',blue,'^')]:
    y=[1000*c[(c.k==k)&(c.v==v)][key].median() for k,v in order]
    l.plot(x,y,marker,color=clr,ms=7)
l.set(yscale='log',ylim=(4,330),xlabel='输入空间大小 log2(V^K)',ylabel='墙钟时间中位数（毫秒）',xticks=x)
l.legend(['Cubic 构造','Cubic 首检','100 变体并行构造与候选检查'],loc='upper left',frameon=False,fontsize=9)
head(r,'本机下界与作者缓存的逐对差值')
d=pd.read_csv('results/official-paired.csv',low_memory=False)
for i,(k,v) in enumerate(order):
    z=d[(d.k==k)&(d.v==v)&(d.strategy>1)]
    z=z[abs(z.delta_pp)>1e-5]
    r.scatter(i+np.random.default_rng(i).uniform(-.20,.20,len(z)),z.delta_pp,c=blue,s=10,alpha=.5,lw=0)
    r.text(i,.89,str(len(z)),ha='center',color=ink,fontsize=9)
r.axhline(0,color=ink,lw=.9)
r.set(xticks=range(5),xticklabels=keys,ylim=(-.9,1.02),xlim=(-.55,4.55),ylabel='本机减作者（百分点）',xlabel='长度 K / 词表 V，顶端为超阈值对数')
save(f,'scale-difference','来源  official-cost.csv、official-paired.csv。左图为不同线程数的实际批次，未计入存盘和二次审计。右图仅画 100 种变体中绝对概率差大于 1e-7 的记录。')

if Path('results/R3-models.csv').exists():
    f,l,r=frame(4,'论文与两组本机实验','左侧对照 Max-of-4 的论文表 1 与本机计算。右侧按同一配置种子并排比较，两个面板均保留全部 151 个种子。')
    head(l,'正确比例与认证下界（%）')
    methods=['Brute','Cubic','SubCubic','LowQK','LowEU','LowBoth']
    retrained=pd.read_csv('results/R3-summary.csv').set_index('method').loc[methods]
    paper=s[s.k==4].set_index('method').loc[methods]
    for i,(vals,col) in enumerate([(paper.paper,ink),(paper['mean'],teal),(retrained['mean'],amber)]):
        l.bar(np.arange(len(methods))+.24*(i-1),vals*100,.225,color=col)
    l.set(xticks=range(6),xticklabels=methods,ylim=(0,126),yticks=range(0,101,20))
    l.legend(['论文','原权重重算','独立重训'],ncol=3,frameon=False,loc='upper center',fontsize=9)
    head(r,'逐模型错误数（双对数坐标）')
    rr=pd.read_csv('results/R3-models.csv').set_index('seed')
    off=p[p.k==4].set_index('seed').loc[rr.index]
    x,y=(1-off.Brute)*64**4,(1-rr.Brute)*64**4
    assert x.min()>0 and y.min()>0
    ring=[min(x.min(),y.min())*.7,max(x.max(),y.max())*1.4]
    r.set(xscale='log',yscale='log',xlim=ring,ylim=ring,xlabel='原权重重算',ylabel='独立重训')
    r.plot(ring,ring,color=gray,ls='--',lw=1)
    r.scatter(x,y,s=19,color=blue,alpha=.7,lw=0)
    save(f,'retrain','来源  表 1、official-summary.csv、R3-summary.csv 及两组 models.csv。每模型均枚举 16,777,216 个输入。虚线表示两组错误数相同。')


f,l,r=frame(5,'QK 接近秩一时，哪些界会更紧','同一批 151 份 Max-of-4 官方权重。左图重建论文图 4 的 svd 拟合，右图对照只相差注意力均值修正的一对策略。')
head(l,'按 QK 残差的 SVD 上界分组')
data=pd.read_csv('results/official-paired.csv',low_memory=False)
data=data[data.k==4].pivot(index='seed',columns='strategy',values='local')
ratio=c[c.k==4].set_index('seed').loc[data.index,'qk_ratio'].to_numpy()
recovery=(data.loc[:,22:31].max(axis=1)/data[0]).to_numpy()
coef=np.polyfit(ratio,recovery,1)
r2=np.corrcoef(ratio,recovery)[0,1]**2
l.scatter(ratio,100*recovery,s=21,c=teal,lw=0,alpha=.65)
ends=np.array([min(ratio),max(ratio)])
l.plot(ends,100*np.polyval(coef,ends),color=ink,lw=1.4)
l.set(xlabel='EQKE 的第一与第二奇异值之比',ylabel='恢复的准确率（%）')
l.text(.06,.91,f'R² = {r2:.3f}',transform=l.transAxes,weight='bold')
head(r,'固定 QK 和 EU 后的均值修正消融')
r.scatter(100*data[3],100*data[2],s=22,c=blue,lw=0,alpha=.72)
r.plot([0,85],[0,85],ls='--',color=gray)
r.set(xlabel='去掉均值修正的下界（%）',ylabel='采用均值修正的下界（%）',xlim=(0,85),ylim=(0,85))
r.text(.52,.09,f'平均差 {100*(data[2]-data[3]).mean():.2f} 个百分点',transform=r.transAxes,weight='bold')
fit=dict(slope=coef[0],intercept=coef[1],r2=r2,mean_correction=float((data[2]-data[3]).mean()),
         n=len(data),positive=int((data[2]>data[3]).sum()))
Path('results/fit.json').write_text(json.dumps(fit,indent=2))
save(f,'mechanism','来源  official-paired.csv、official-cost.csv。左图按种子在 ID 22–31 取最高下界后除以全域准确率。右图 ID 2 对 ID 3，虚线为相等。')

