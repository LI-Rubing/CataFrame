import glob,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
ev=Path(sorted(glob.glob(str(root/'evaluations/prism_ours_*')))[-1])
m={r['method']:r for r in json.loads((ev/'metrics.json').read_text())}
methods=['prism_fl','ours','uniform_pool']
labels=['PRISM-FL','Ours v1','Uniform']
colors=['#C44E52','#2F6B57','#7A7A7A']
metrics=[('accuracy','Accuracy'),('macro_f1','Macro-F1'),('edit','Edit'),('F1@25','F1@25')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
fig,axs=plt.subplots(2,2,figsize=(8.2,5.2),sharey=True)
for ax,(key,title) in zip(axs.flat,metrics):
 vals=[100*m[x][key] for x in methods]
 bars=ax.bar(np.arange(3),vals,color=colors,width=.68)
 ax.set_title(title,loc='left',fontweight='bold')
 ax.set_ylim(0,100);ax.set_xticks(np.arange(3),labels,rotation=12,ha='right')
 ax.grid(axis='y',alpha=.18,linewidth=.7)
 for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+1.5,f'{v:.1f}',ha='center',va='bottom',fontsize=8)
fig.suptitle('CataFrame val10: frozen 32B three-arm pilot',x=.055,ha='left',fontsize=12,fontweight='bold')
fig.text(.055,.015,'Same videos, K, candidate pool, prompt, timestamps, and model. Contextual SOTA is reported separately.',fontsize=8,color='#555555')
fig.tight_layout(rect=(0,.04,1,.95))
fig.savefig(root/'metrics_comparison.png',dpi=220)
fig.savefig(root/'metrics_comparison.pdf')
