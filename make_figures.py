"""Make initial figures from a run; adapt these for your scientific claim."""
from pathlib import Path
import argparse,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT

def mean_rows(rows,field):return np.mean([float(r[field]) for r in rows])

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=int,choices=range(1,6),required=True)
    p.add_argument('--split',choices=('development','test'),default='development');p.add_argument('--input',type=Path)
    a=p.parse_args();folder=a.input or ROOT/'results'/f'project{a.project}_{a.split}'
    rows=list(csv.DictReader((folder/'metrics.csv').open()))
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    if a.project in (1,5):
        scenarios=sorted(set(r['scenario'] for r in rows));fig,axes=plt.subplots(2,2,figsize=(11,7),squeeze=False)
        fields=('balanced_accuracy','wrong_labels_found') if a.project==1 else ('recall_1','rare_disagreement')
        xfield='budget' if a.project==1 else 'landmarks'
        for i,sc in enumerate(scenarios):
            for j,field in enumerate(fields):
                ax=axes[i,j]
                for method in sorted(set(r['method'] for r in rows)):
                    rs=[r for r in rows if r['scenario']==sc and r['method']==method]
                    if method=='full_kernel':
                        ax.axhline(mean_rows(rs,field),ls='--',color='black',label=method);continue
                    xs=sorted(set(int(r[xfield]) for r in rs))
                    ax.plot(xs,[mean_rows([r for r in rs if int(r[xfield])==x],field) for x in xs],marker='o',label=method)
                ax.set(title=sc.replace('_',' '),xlabel=xfield.replace('_',' '),ylabel=field.replace('_',' '));ax.grid(alpha=.2)
        axes[0,1].legend(fontsize=7,loc='best')
    elif a.project==2:
        fig,ax=plt.subplots(figsize=(9,5))
        if a.split=='test':
            for method in sorted(set(r['method'] for r in rows)):
                rs=[r for r in rows if r['method']==method];xs=sorted(set(int(r['batch']) for r in rs))
                ax.plot(xs,[mean_rows([r for r in rs if int(r['batch'])==x],'balanced_accuracy') for x in xs],marker='o',label=method)
            ax.set_xlabel('Chronological batch')
        else:
            labels=sorted(set(r['control'] for r in rows));methods=sorted(set(r['method'] for r in rows));width=.8/len(methods)
            for j,method in enumerate(methods):
                vals=[mean_rows([r for r in rows if r['control']==x and r['method']==method and r['phase']=='after_feedback'],'balanced_accuracy') for x in labels]
                ax.bar(np.arange(len(labels))+j*width,vals,width,label=method)
            ax.set_xticks(np.arange(len(labels))+.4-width/2,labels)
        ax.set_ylabel('Balanced accuracy');ax.legend(fontsize=8)
    elif a.project==3:
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,field in zip(axes,('error_plus_cost','request_rate')):
            for method in sorted(set(r['method'] for r in rows)):
                rs=[r for r in rows if r['method']==method];xs=sorted(set(float(r['cost']) for r in rs))
                ax.plot(xs,[mean_rows([r for r in rs if float(r['cost'])==x],field) for x in xs],marker='o',label=method)
            ax.set(xlabel='Cost per request',ylabel=field.replace('_',' '));ax.grid(alpha=.2)
        axes[1].legend(fontsize=8);fig.suptitle('People receive equal weight in these averages')
    else:
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        fig,axes=plt.subplots(1,2,figsize=(10,4));codes={'ruled_out_in_family':0,'unresolved':1,'certified_feasible':2}
        cmap=ListedColormap(['#be5d55','#e4c86b','#5eaa8a'])
        for ax,target in zip(axes,(.25,.95)):
            values=np.zeros((3,3))
            for i,n in enumerate((200,500,1500)):
                for j,w in enumerate((0.,.1,.2)):
                    r=next(r for r in rows if int(r['seed'])==841 and r['method']=='binomial' and int(r['per_class_calibration'])==n and float(r['prior_center'])==.5 and float(r['prior_width'])==w and float(r['coverage_target'])==target)
                    values[i,j]=codes[r['status']]
            ax.imshow(values,vmin=0,vmax=2,cmap=cmap,origin='lower',aspect='auto')
            ax.set(xticks=[0,1,2],xticklabels=['0.00','0.10','0.20'],yticks=[0,1,2],yticklabels=['200','500','1500'],
                xlabel='Full width of prior interval',ylabel='Calibration observations per class',title=f'Coverage target {target:.2f}')
        fig.suptitle('Binomial baseline; seed 841; prior center 0.50')
        fig.legend(handles=[Patch(color=cmap(i),label=s.replace('_',' ')) for s,i in codes.items()],loc='lower center',ncol=3,fontsize=8)
    fig.tight_layout(rect=(0,.07,1,.94));fig.savefig(folder/'baseline_summary.png',dpi=160);plt.close(fig)
    print(folder/'baseline_summary.png')

if __name__=='__main__':main()
