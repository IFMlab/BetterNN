"""Map the BetterNN inputs to the BoltzDock score tables."""
from pathlib import Path
import argparse
import csv
import struct
import gzip
import numpy as np
from paper_analysis import TARGETS, check


def score_path(data, name):
    """The scored exports are the training tables; keep repeated IDs in source order."""
    target, scale = name.split('_')
    scoring = data / 'scoring'
    if target == 'AmpC' and scale in ('1M', '10M'):
        return (scoring / 'LSD_AmpC' / 'boltzdock_results' / (name + '_final')
                / (name + '_unidock_combined_scores.csv.gz'))
    if target not in TARGETS or scale != '1M':
        raise ValueError(f'Unknown training library: {name}')
    suffix = ('_unidock_labeled_consensus_scores.csv' if target == 'ADRA2B'
              else '_boltzdock_labeled_consensus_scores.csv.gz')
    return (scoring / 'LSD_1M_BoltzDock_ROMEO' / ('LSD_' + target)
            / 'boltzdock_results' / (name + '_final') / (name + suffix))


def cnr(data,out):
    base=data/'scoring/CNR1/boltzdock_results/CNR1_10M_final'
    original=base/'CNR1_10M_unidock_combined_scores.csv.gz'
    labels=base/'CNR1_10M_unidock_labeled_consensus_scores.csv.gz'
    key='consensus_score'
    pool=data/'derived/CNR1_10M_filtered.csv.gz'
    # Filtering retained order. Walk both archives and check every kept row.
    ix=np.lib.format.open_memmap(out/'CNR1_10M_source_rows.npy',mode='w+',dtype='i4',shape=(9998702,))
    n=0
    with gzip.open(original,'rt') as raw, gzip.open(pool,'rt') as inp, gzip.open(labels,'rt') as lab:
        rows=csv.reader(raw)
        annotated=csv.reader(lab)
        head=next(rows)
        h=next(annotated)
        j,l=head.index('query_id'),head.index(key)
        k=h.index('is_active')
        keep=csv.reader(inp)
        check(next(keep)==['query_id','is_active','consensus_score'],'Pool columns')
        row=next(keep)
        for i,(r,a) in enumerate(zip(rows,annotated,strict=True)):
            if a[0]!=r[j]: raise ValueError(f'CNR1 archive alignment: {i}')
            if row is None or r[j]!=row[0]:
                continue
            check(int(a[k])==int(row[1]),f'CNR1 activity: row {i}')
            check(struct.pack('f',float(r[l]))==struct.pack('f',float(row[2])),f'CNR1 score: row {i}')
            ix[n]=i
            n+=1
            row=next(keep,None)
    check(row is None and n==len(ix) and i+1==9999138,f'CNR1 aligned {n} of {len(ix)}')
    ix.flush()
    print('CNR1 pool:',n,'entries',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cnr(a.data,a.out)
