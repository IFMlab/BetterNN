"""Independent checks for the mixed-in and held-out control series."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from paper_join import score_path
from paper_analysis import check


def subpool(mask,n):
    if n==len(mask):
        return np.arange(n)
    b=np.flatnonzero(mask)
    bg=np.random.RandomState(0).choice(np.flatnonzero(~mask),n-len(b),replace=False)
    return np.sort(np.concatenate([bg,b]))


def strata(labels):
    order=np.argsort(labels,kind='stable')
    return np.split(order,np.cumsum(np.bincount(labels))[:-1])


def choose(groups,n,seed):
    """Same per-cluster draw and truncation as the archived retrospective scan."""
    rng=np.random.RandomState(seed)
    q=max(1,n//len(groups))
    chosen=np.concatenate([rng.choice(g,min(len(g),q),replace=False) for g in groups if len(g)])
    if len(chosen)<n:
        missing=np.ones(sum(map(len,groups)),dtype=bool)
        missing[chosen]=False
        chosen=np.concatenate([chosen,rng.choice(np.flatnonzero(missing),n-len(chosen),replace=False)])
    return np.sort(chosen[:n])


def controls(data,out):
    summary=[]
    raw=pd.read_csv(data/'results/ampc_sizes_romeo_long.csv')
    assay=pd.read_csv(data/'assays/ampc_in_vitro_data.csv')
    numeric=pd.to_numeric(assay['Ki (uM)'],errors='coerce').notna()
    known=set(assay.loc[numeric,'ZINC ID'])
    for lib,directory,size,n in [('1M','ampc1',1000000,499),('10M','ampc10',9988527,998)]:
        ix=np.load(data/'derived'/f'AmpC_{lib}_source_rows.npy')
        mask=np.load(data/directory/f'AmpC_{size}_is_binder.npy').astype(bool)
        # Input order and duplicates matter. In S6 first ID occurrence is used.
        file=score_path(data, f'AmpC_{lib}')
        ids=pd.read_csv(file,usecols=['query_id']).query_id
        eligible=ix[(~ids.duplicated().to_numpy()[ix]) & ~mask]
        check(len(eligible)==len(ix)-int(mask.sum()),'S6 pool')
        if lib=='10M':
            historical=pd.read_csv(data/'results/ampc_invitro_compounds.csv')
            flagged=set(historical.loc[historical.seen_in_training,'ZINC ID'])
            available=set(assay.loc[assay['Ki (uM)']!='HB','ZINC ID'])
            check(flagged==set(ids[ids.isin(available-known)]),'Potential panel overlap')
        check(not ids.iloc[eligible].isin(known).any(),'Control leakage')
        del ids
        for rep in range(10):
            sel=np.sort(np.random.RandomState(1000+rep).choice(len(eligible),n,replace=False))
            np.save(out/f'heldout_{lib}_r{rep}_source_rows.npy',eligible[sel])
        for path in sorted((data/'clusters').glob(f'AmpC_{lib}_*_clusters.npy')):
            N=int(path.stem.split('_')[2])
            labels=np.load(path)
            check(len(labels)==N,'Cluster count')
            rows=subpool(mask,N)
            local=mask[rows]
            check(local.sum()==mask.sum(),'Subpool active rows')
            np.save(out/f'AmpC_{lib}_{N}_scan_rows.npy',ix[rows])
            g=raw[(raw.library==lib)&(raw.pool_size==N)]
            check(len(g)>0 and g.n_total.eq(N).all(),'Pool size')
            # Reconstruct the size-scan draws for Figure 8.
            if N==len(ix):
                parts=strata(labels)
                for run in g[g.n_labeled==n].itertuples():
                    sampled=choose(parts,n,run.seed)
                    count=int(local[sampled].sum())
                    summary.append(dict(library=lib,seed=run.seed,n=n,
                                        recorded=run.n_binders_in_train,reconstructed=count))
                    np.save(out/f'scan_{lib}_s{run.seed}_source_rows.npy',ix[rows[sampled]])
                del parts
    tab=pd.DataFrame(summary)
    check(len(tab)==20 and tab.recorded.eq(tab.reconstructed).all(),'Retrospective draw checks')
    print('Control draws: 20; scan training-set active-count checks:',len(tab))


def ratios(out):
    df=pd.read_csv(out/'six_enrichment.csv')
    x=df[(df.level==0)&(df.cutoff_pct==1)].pivot(index='protein',columns='method',values='hits_mean')
    z=x.where(x>0)  # S4 convention: both methods recovered hits
    for a,b in [('oracle','surrogate'),('surrogate','docking'),('oracle','docking')]:
        x[a+'/'+b]=z[a]/z[b]
    x.to_csv(out/'six_top1_ratios.csv')
    print('S4 median ratios:',x.filter(like='/').median().round(4).to_list())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    ratios(a.out)
    controls(a.data,a.out)
