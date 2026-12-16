"""Calculate the 100K comparisons from the individual score files."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

T = ['ADRA2B','CNR1','DRD4','MTR1A','SC6A4','SGMR2']
def check(b, message):
    if not b:
        raise ValueError(message)

def analyze(root):
    base = root/'sources_100k'
    results=root/'results'
    scores=root/'scoring/LSD_BoltzDock_100K_results'
    s1=pd.read_csv(results/'paper_figS1_roc_100k_auc.csv').set_index(['target','score'])
    metrics=[]; efr={}
    def record(target,series,family,labels,values):
        labels=np.asarray(labels,dtype=int);values=np.asarray(values,dtype=float)
        check(np.isfinite(values).all() and set(labels)=={0,1},(target,series))
        auc=roc_auc_score(labels,values)
        metrics.append((target,series,family,len(values),labels.sum(),auc))
    def enrichment(target,method,labels,values):
        labels=np.asarray(labels,dtype=int)
        hits=np.cumsum(labels[np.argsort(-np.asarray(values),kind='stable')])
        for pct in (1,2,5,10,20,50):
            k=(len(labels)*pct+99)//100
            h=int(hits[k-1]); ef=h*len(labels)/(labels.sum()*k)
            key=target,method,f'{pct}%'
            efr[key]=(k,h,ef)
    for t in T:
        name=t.lower()+'_random100k_with_boltz.csv'
        b=pd.read_csv(base/'boltz2_may'/name,usecols=['zincid','is_binder','affinity_probability_binary'])
        lookup=pd.read_csv(base/'boltz2_may'/(t+'_prob-rank.tsv'),sep='\t',names=['id','p']).set_index('id').p
        check(b.zincid.is_unique and lookup.index.is_unique,t)
        needs=b.is_binder.eq(1)&b.affinity_probability_binary.isna()
        b.loc[needs,'affinity_probability_binary']=b.loc[needs,'zincid'].map(lookup)
        valid=b.affinity_probability_binary.notna()
        check(valid[b.is_binder.eq(1)].all(),t+' active scores')
        v=b.loc[valid]; x=v.affinity_probability_binary
        record(t,'Boltz-2','2A / 3',v.is_binder,x)
        enrichment(t,'Pure Boltz-2',v.is_binder,x)
        v=pd.read_csv(root/'boltz100'/name,usecols=['is_binder','affinity_probability_binary']).dropna()
        record(t,'Boltz-2','Table 2 / S1',v.is_binder,v.affinity_probability_binary)
        pool=pd.read_csv(root/'boltz100'/name,usecols=['smiles','is_binder'])
        ligand=pd.read_csv(base/'ligunity'/(t+'_100K_all_scores.csv'))
        check(pool.groupby('smiles').is_binder.nunique().max()==1,t)
        check(ligand.SMILES.is_unique,t)
        label=ligand.SMILES.map(pool.drop_duplicates('smiles').set_index('smiles').is_binder)
        check(label.notna().all() and label.sum()==pool.is_binder.sum(),t)
        record(t,'LigUnity','Table 2',label,ligand.Score)
        path=base/'karmadock'
        labels=pd.read_csv(path/(t+'_labels.csv'))
        v=pd.read_csv(path/(t+'_scores.csv'))
        joined=v.merge(labels,left_on='pdb_id',right_on='id',validate='one_to_one')
        check(len(v)==len(joined) and joined.label.sum()==labels.label.sum(),t)
        for column,method in [('karma_score','KarmaDock'),('karma_score_ff','KarmaDock ff'),
                              ('karma_score_aligned','KarmaDock aligned')]:
            record(t,method,'Table 2' if method=='KarmaDock' else 'KarmaDock variants',
                   joined.label,joined[column])
    uni=pd.read_csv(base/'unidock'/'standalone.csv',usecols=['target','is_binder','rank_score','vina_score'])
    check(np.allclose(uni.rank_score,-uni.vina_score),'UniDock orientation')
    check(set(uni.target)==set(T),'UniDock targets')
    for t,v in uni.groupby('target'):
        record(t,'Uni-Dock','3 only',v.is_binder,v.rank_score)
    for file,name,method in [('boltzdock_unidock','Uni-Dock','BoltzDock'),('boltzina_vina','Vina','Boltzina')]:
        u=pd.read_csv(scores/(file+'_boltz2_consensus_ligand_scores.csv.gz'))
        check(set(u.Target)==set(T),file)
        for t,v in u.groupby('Target'):
            for what,val in [(name,-v.docking_score),(method,v.affinity_probability_binary),
                             (method+' Cons',v.consensus_score)]:
                record(t,what,'pose1/cycle1',v.is_active,val)
            enrichment(t,name+' docking',v.is_active,-v.docking_score)
            enrichment(t,'Boltz-2 rescoring ('+name+' poses)',v.is_active,v.affinity_probability_binary)
            if name=='Uni-Dock':
                enrichment(t,'BoltzDock Cons',v.is_active,v.consensus_score)
    metrics=pd.DataFrame(metrics,columns=['target','method','run','n','positives','auc'])
    subset=metrics[(metrics.run.eq('pose1/cycle1') & ~metrics.method.str.endswith(' Cons')) |
                   metrics.run.eq('Table 2 / S1')].set_index(['target','method'])
    check(len(subset)==len(s1)==30,'Figure S1 series')
    for key, row in s1.iterrows():
        item=subset.loc[key]
        check(item.n==row.n_molecules and item.positives==row.n_actives
              and abs(item.auc-row.roc_auc)<.000051, key)
    primary=metrics[~((metrics.run=='pose1/cycle1') & metrics.method.eq('Uni-Dock')) &
                    ~metrics.run.isin(['Table 2 / S1','KarmaDock variants','Table 2'])]
    med=primary.groupby('method').auc.median()
    groups={'Vina':'Docking', 'Uni-Dock':'Docking', 'Boltzina':'Boltz-like',
            'BoltzDock':'Boltz-like', 'Boltzina Cons':'Consensus', 'BoltzDock Cons':'Consensus'}
    bars=pd.DataFrame({'group':groups, 'roc_auc_median':med.loc[list(groups)]})
    bars.index.name='method'
    bars['delta_median']=bars.roc_auc_median-med['Boltz-2']
    rows=[]
    mapping={'Vina':'Vina docking','Uni-Dock':'Uni-Dock docking','Boltz-2':'Pure Boltz-2',
             'BoltzDock':'Boltz-2 rescoring (Uni-Dock poses)','BoltzDock Cons':'BoltzDock Cons'}
    for series in ['Boltz-2 / Vina','Boltz-2 / Uni-Dock','BoltzDock / Uni-Dock','BoltzDock Cons / Uni-Dock']:
        for cutoff in (1,2,5,10,20,50):
            a,b=series.split(' / '); q=f'{cutoff}%'
            vs=[]
            for t in T:
                num=efr[t,mapping[a],q][2];den=efr[t,mapping[b],q][2]
                vs.append(num/den if num>0 and den>0 else np.nan)
            n=np.isfinite(vs).sum()
            check(n>=2,(series,cutoff))
            sd=np.nanstd(vs,ddof=1)
            rows.append(('a (100k)',series,cutoff,n,*vs,np.nanmedian(vs),sd,1.253*sd/np.sqrt(n)))
    check(len(rows)==24,'Fig 2A')
    return {
        'auc_by_target':metrics,
        'early_enrichment':pd.DataFrame([(*k,*v) for k,v in efr.items()],
            columns=['target','method','cutoff','k','hits','ef']),
        'figure2a':pd.DataFrame(rows,columns=['panel','series','cutoff_pct','n_targets',*T,'median','sd','se_median']),
        'figure3':bars.reset_index()
    }

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path,help='Unpacked BoltzDock-Data directory')
    p.add_argument('out',type=Path,help='Output directory for 100K metrics')
    args=p.parse_args()
    out=args.out.resolve()
    data=args.data.resolve()
    if out.exists() or data in out.parents:
        p.error('Choose an unused directory outside the release.')
    tables=analyze(data)
    out.mkdir(parents=True)
    for name,df in tables.items():
        df.to_csv(out/(name+'.csv'),index=False,float_format='%.10g')
    print(f"100K: {len(T)} targets, {len(tables['early_enrichment'])} enrichment factors, "
          f"{len(tables['figure2a'])} median ratios and {len(tables['figure3'])} ROC-AUC differences.")
