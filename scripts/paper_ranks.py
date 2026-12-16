"""Rebuild enrichment profiles and per-repeat active ranks from saved predictions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from paper_join import score_path
from paper_analysis import compare, check, CUTS, TARGETS

BUDGET = dict(zip(TARGETS,[.0015,.15,.0003,.005,.0005,.002]))
LEVELS = [10.,5.,1.,.5,.1]
COLS = ['score_docking_oriented','score_affinity_probability']


def extract(scores, mask, ids, y, dataset, method, seed, level=0, rerank=False):
    """Stable descending order. Rank 1 is best; level is a percentage."""
    order=np.argsort(-scores,kind='stable')
    if rerank:
        k=int(len(order)*level/100)
        sub=order[:k]
        order[:k]=sub[np.argsort(-y[sub],kind='stable')]
    pos=np.flatnonzero(mask[order])+1
    return pd.DataFrame(dict(dataset=dataset,method=method,level=level,seed=seed,
                             N=len(order),A=int(mask.sum()),rank=pos,
                             query_id=ids[order[pos-1]],pool_row=order[pos-1]))


def summaries(ranks):
    frames=[]
    keys=['dataset','method','level','seed','N','A']
    for k,g in ranks.groupby(keys):
        rec=dict(zip(keys,k))
        for pct in CUTS:
            n=int(rec['N']*pct/100)
            h=int((g['rank']<=n).sum())
            frames.append(dict(**rec,cutoff_pct=pct,hits=h,EF=(h/n)/(rec['A']/rec['N'])))
    df=pd.DataFrame(frames)
    return df.groupby(['dataset','method','level','cutoff_pct'],as_index=False).agg(
        n_seeds=('hits','size'),hits_mean=('hits','mean'),hits_sd=('hits',lambda x:x.std(ddof=0)),
        EF_mean=('EF','mean'),EF_sd=('EF',lambda x:x.std(ddof=0)))


def roc(d, target, key, gold):
    rec=[]
    for col,name in zip(COLS+[key],['UniDock','BoltzDock','BoltzDock Cons']):
        rec.append(dict(target=target,score=name,roc_auc=roc_auc_score(gold,d[col]),
                        n_molecules=len(d),n_actives=int(gold.sum())))
    return rec


def validate_labels(df,col,ix,y,binder):
    check(len(ix)==len(y) and np.all(ix[1:]>ix[:-1]),'Source row order')
    check(np.array_equal(df[col].to_numpy(dtype='f4')[ix],y),'Training score mismatch')
    check(np.array_equal(df.is_active.to_numpy()[ix],binder),'Activity mismatch')
    dock=-df.docking_score.to_numpy()
    prob=df.affinity_probability_binary.to_numpy()
    val=.5*((dock-dock.min())/np.ptp(dock)+(prob-prob.min())/np.ptp(prob))
    err=np.max(abs(df[col].to_numpy()-val))
    check(err <= (5.01e-11 if col=='consensus_score' else 5e-15),f"Consensus mismatch {err}")
    return err


def prediction(folder,target,budget,seed):
    with np.load(folder/f'{target}.npz') as arrays:
        return arrays[f'b{budget:g}_s{seed}']


def six(data,out):
    r=data/'results'
    frames=[]; auc=[]; verified=[]
    for t,b in BUDGET.items():
        name=t+'_1M'
        key='score_consensus_0p5_0p5'
        df=pd.read_csv(score_path(data, name),
                       usecols=['query_id','is_active','docking_score','affinity_probability_binary',key]+COLS)
        ix=np.load(data/'derived'/f'{name}_source_rows.npy')
        y=np.load(data/'pools'/f'{t}_1000000_y_boltz.npy')
        mask=np.load(data/'pools'/f'{t}_1000000_is_binder.npy').astype(bool)
        err=validate_labels(df,key,ix,y,mask)
        verified.append([name,len(df),len(ix),int(mask.sum())])
        auc.extend(roc(df,t,key,df.is_active))
        ids=df.query_id.to_numpy()[ix]
        dock=df.score_docking_oriented.to_numpy(dtype='f4')[ix]
        for meth,s in [('oracle',y),('docking',dock)]:
            frames.append(extract(s,mask,ids,y,t,meth,-1))
        for seed in range(100,110):
            pred=prediction(data/'predictions',t,b,seed).astype('f4',copy=False)
            check(len(pred)==len(ix) and np.isfinite(pred).all(),'Invalid prediction array')
            frames.append(extract(pred,mask,ids,y,t,'surrogate',seed))
            for lev in LEVELS:
                frames.append(extract(pred,mask,ids,y,t,'rescored',seed,lev,True))
        print(t,'verified inputs and ranked',flush=True)
    ranks=pd.concat(frames,ignore_index=True)
    ranks.to_csv(out/'six_binder_ranks.csv',index=False)
    g=summaries(ranks).rename(columns={'dataset':'protein'})
    g.to_csv(out/'six_enrichment.csv',index=False)
    ref=pd.read_csv(r/'paper_rescore_experiment_table.csv').fillna({'level':0})
    compare(g,ref[ref.protein.isin(TARGETS)],['protein','method','level','cutoff_pct'],
            dict(hits_mean=.0051,hits_sd=.0051,EF_mean=.000051,EF_sd=.000051,n_seeds=0),'Figure 6')
    auc=pd.DataFrame(auc)
    auc.to_csv(out/'six_roc.csv',index=False)
    ref=pd.read_csv(r/'paper_figS2_roc_1M_auc.csv')
    compare(auc,ref[ref.target.isin(TARGETS)],['target','score'],
            dict(roc_auc=.000051,n_actives=0,n_molecules=0),'Figure S2')
    return verified

def ampc(data,out):
    r=data/'results'
    assay=pd.read_csv(data/'assays/ampc_in_vitro_data.csv')
    known=set(assay.loc[pd.to_numeric(assay['Ki (uM)'],errors='coerce').notna(),'ZINC ID'])
    frames=[]; auc=[]; verified=[]
    for lib,folder,n,b in [('1M','ampc1',1000000,.0005),('10M','ampc10',9988527,.0001)]:
        name='AmpC_'+lib
        file=score_path(data, name)
        key='consensus_score'
        df=pd.read_csv(file,usecols=['query_id','affinity_probability_binary','docking_score',key]+COLS)
        df['is_active']=df.query_id.isin(known)
        if lib=='1M':
            fixed=known.intersection(df.query_id)
        unique=~df.query_id.duplicated()
        # Figure 7 fixes the same 291 actives for both scales, using the first ID occurrence.
        auc.extend(roc(df.loc[unique,COLS+[key]],lib,key,df.query_id[unique].isin(fixed)))
        ix=np.load(data/'derived'/f'{name}_source_rows.npy')
        y=np.load(data/folder/f'AmpC_{n}_y_consensus.npy')
        mask=np.load(data/folder/f'AmpC_{n}_is_binder.npy').astype(bool)
        err=validate_labels(df,key,ix,y,mask)
        verified.append([name,len(df),len(ix),int(mask.sum())])
        q=df.query_id.to_numpy()[ix]
        # Figure 9 uses the first occurrence in the filtered scan pool.
        keep=~pd.Index(q).duplicated()
        if lib=='10M':
            base=data/'baseline'
            dx=df.score_docking_oriented.to_numpy(dtype='f4')[ix]
            scaled=.1+.8*(dx-dx.min())/np.ptp(dx)
            raw=np.load(base/'AmpC_10M_9988527_y_docking.npy')
            check(np.array_equal(raw,scaled),'UniDock production labels')
            pool=np.flatnonzero(~mask)
            np.save(out/'uniform_pool_source_rows.npy',ix[pool])
            for rep in range(10):
                # choice(replace=False) takes a permutation prefix. Each budget resets the seed.
                order=np.random.RandomState(1000+rep).choice(len(pool),1000000,replace=False)
                for n_draw in [100,500,1000,5000,10000,50000,100000,500000,1000000]:
                    selected=np.sort(order[:n_draw])
                    np.save(out/f'ampc_n{n_draw}_draw_{rep}_source_rows.npy',ix[pool[selected]])
            del pool,dx,scaled,raw
        ids=q[keep]; mask=mask[keep]; y=y[keep]
        # Index repeated IDs to limit memory use.
        original=df.query_id.to_numpy()
        positions=ix[keep].copy()
        affected=~unique.to_numpy()[positions]
        if affected.any():
            repeated=set(ids[affected])
            lookup={}
            for i,ident in enumerate(original):
                if ident in repeated:
                    lookup.setdefault(ident,i)
                    if len(lookup)==len(repeated):
                        break
            positions[affected]=[lookup[k] for k in ids[affected]]
        check(np.array_equal(original[positions],ids),lib+' reference row lookup')
        check(mask.sum()==291 and len(ids)==(999754 if lib=='1M' else 9988526),lib+' cohort')
        pd.DataFrame({'query_id':ids[mask]}).to_csv(out/f'{name}_actives.csv',index=False)
        for method,s in [('oracle',y),('docking',df.score_docking_oriented.to_numpy('f4')[positions]),
                         ('probability',df.score_affinity_probability.to_numpy('f4')[positions])]:
            frames.append(extract(s,mask,ids,y,lib,method,-1))
        del df,original,positions,q,unique
        for seed in range(100,110):
            pred=prediction(data/folder,'AmpC',b,seed).astype('f4')[keep]
            frames.append(extract(pred,mask,ids,y,lib,'surrogate',seed))
        print('AmpC',lib,len(ids),mask.sum(),flush=True)
    ranks=pd.concat(frames,ignore_index=True)
    ranks.to_csv(out/'ampc_binder_ranks.csv',index=False)
    g=summaries(ranks).rename(columns={'dataset':'library'})
    g.to_csv(out/'ampc_enrichment.csv',index=False)
    ref=pd.read_csv(r/'paper_ampc_ef_table.csv')
    ref=ref[ref.library.isin(['1M','10M']) & ref.method.isin(['oracle','docking','surrogate'])].copy()
    ref['cutoff_pct']=ref.cutoff.str.rstrip('%').astype(float)
    compare(g[g.method!='probability'],ref,['library','method','cutoff_pct'],
            dict(hits_mean=.0051,hits_sd=.0051,EF_mean=.00051,EF_sd=.00051),'Figure 9')
    auc=pd.DataFrame(auc).rename(columns={'target':'library'})
    auc.to_csv(out/'ampc_roc.csv',index=False)
    compare(auc,pd.read_csv(r/'paper_ampc_roc_auc.csv'),['library','score'],
            dict(roc_auc=.000051,n_actives=0,n_molecules=0),'Figure 7')
    return verified


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for func in [six,ampc]:
        rows=func(args.data,args.out)
        pd.DataFrame(rows,columns=['dataset','input_rows','pool_rows','active_rows']
                     ).to_csv(args.out/(func.__name__+'_labels.csv'),index=False)
