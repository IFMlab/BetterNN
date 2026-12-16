"""AmpC reference compounds and enrichment at the 10M training budget."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from paper_analysis import check


def single(data,out):
    base=data/'single_screen'
    ref=pd.read_csv(base/'reference_scores.csv')
    ids=ref.query_id.to_numpy()
    s=ref.score.to_numpy(dtype='f4')
    with np.load(base/'final.npz') as f:
        n=int(f['N'])
        hist=f['hist']
        top=np.sort(f['topk'])
        check(n==hist.sum()==1468863695,'Full-screen size')
        check(len(ids)==len(set(ids))==286 and np.array_equal(np.sort(s),np.sort(f['bscores'])),
              'Reference compound scores')
    assays=pd.read_csv(data/'assays/ampc_in_vitro_data.csv')
    numeric=pd.to_numeric(assays['Ki (uM)'],errors='coerce').notna()
    check(set(ids)<=set(assays.loc[numeric,'ZINC ID']),'Unknown reference ID')
    cum=np.cumsum(hist[::-1])[::-1]
    ref=pd.read_csv(data/'results/ampc_1B_ef_by_size_ALL.csv')
    ref=ref[ref.train_size==10000000]
    rows=[]
    for row in ref.itertuples():
        k=int(n*(float(row.cutoff.rstrip('%'))/100))
        if k<=len(top):
            threshold=float(top[-k])
        else:
            threshold=float(np.linspace(0.,1.,len(hist)+1)[min(np.searchsorted(-cum,-k),len(hist)-1)])
        count=int((s>=threshold).sum())
        ef=(count/k)/(len(ids)/n)
        check(count==row.A_x and abs(ef-row.EF)<=.000501,f'Single run {row.cutoff}')
        rows.append((row.cutoff,k,threshold,count,ef))
    check(len(rows)==12,'Single-run cutoff coverage')
    pd.DataFrame(rows,columns=['cutoff','n_screened','threshold','hits','EF']).to_csv(
        out/'single_cutoffs.csv',index=False)
    print('AmpC screen:',len(rows),'cutoffs;',len(ids),'reference compounds')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    single(a.data,a.out)
