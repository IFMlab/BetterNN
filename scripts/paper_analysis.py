"""Reproduce the published numerical summaries from frozen run outputs, without training."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lib.metrics import sustained_crossing

TARGETS = ['ADRA2B','CNR1','DRD4','MTR1A','SC6A4','SGMR2']
CUTS = [.01,.02,.05,.1,.2,.5,1,2,5,10,20,50]  # percent
SIZES = [100, 1000, 10000, 100000, 1000000]


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def compare(got, ref, keys, tolerances, title):
    a = got.set_index(keys).sort_index()
    b = ref.set_index(keys).sort_index()
    check(a.index.is_unique and b.index.is_unique and a.index.equals(b.index),
          f"{title}: key mismatch {a.index.symmetric_difference(b.index)[:4]}")
    for col, tol in tolerances.items():
        bad = ~np.isclose(a[col], b[col], equal_nan=True, atol=tol+1e-10, rtol=0)
        if bad.any():
            i = a.index[bad][0]
            raise ValueError(f"{title} {col}: {bad.sum()} mismatches, first {i}: "
                             f"{a.loc[i,col]} versus {b.loc[i,col]}")
    print(f"{title}: {len(a)} rows matched", flush=True)


def budget(d, keys, fractions):
    curves, crossings = [], []
    for group, sub in d.groupby(keys):
        rec = dict(zip(keys,group))
        check(not sub.duplicated(['budget','seed']).any(),f"Repeated run: {rec}")
        oracle = sub.boltz_oracle_auc.mean()
        g = sub.groupby("n_labeled").binder_roc_auc.agg(["mean","std","count"])
        check(np.isfinite(g).all().all(),f"Undefined SD: {rec}")
        g['lower'] = g['mean'] - g['std']
        curves.append(g.reset_index().rename(columns=dict(n_labeled='n_train', count='n_seeds',
                      mean='roc_auc_mean', std='roc_auc_sd')).assign(**rec,oracle_roc_auc=oracle))
        for f in fractions:
            n = sustained_crossing(g.lower, g.index, f * oracle)
            crossings.append(dict(**rec,threshold_frac=f,oracle_roc_auc=oracle,n_train=n,
                             acceleration=rec['dataset_size']/n if n else np.nan,
                             roc_auc_at_crossing=g.at[n,'mean'] if n else np.nan))
    return pd.concat(curves,ignore_index=True),pd.DataFrame(crossings)


def scaling(r, out):
    raw = pd.read_csv(r/'budget_scan_1M_boltzdock_long.csv')
    raw = raw[raw.protein.isin(TARGETS)].rename(columns={'pool_size':'dataset_size'})
    full = raw[raw.dataset_size==1000000]
    seeds = pd.read_csv(r/'paper_al_1M_boltzdock_AUC_1M_rawseeds.csv')
    check(len(full)==1200 and set(full.seed)==set(range(100,110)),'Expected 6 x 20 x 10 runs')
    compare(full.rename(columns=dict(n_labeled="n_train",binder_roc_auc="roc_auc")),
            seeds,['protein','budget','seed'],dict(n_train=0,roc_auc=1e-12,n_binders_in_train=0),'Figure 4')
    curves, cross = budget(raw,['protein','dataset_size'],[.9,.95,.98])
    whole = cross[cross.dataset_size==1000000]
    compare(whole,pd.read_csv(r/'paper_al_1M_boltzdock_AUC_1M_crossings.csv').rename(
            columns={'n_train_crossing':'n_train'}),['protein','threshold_frac'],
            dict(n_train=0,roc_auc_at_crossing=.00005,acceleration=.051),'Table 5 / Figures S3–S4')
    for f in (.9,.95,.98):
        file = r/f'paper_al_1M_boltzdock_acceleration_OVERLAY8_t{int(f*100):03d}_data.csv'
        ref = pd.read_csv(file)
        compare(cross[cross.threshold_frac==f],ref[ref.protein.isin(TARGETS)],
                ['protein','dataset_size'],dict(n_train=0,acceleration=.051),'Scaling '+str(f))
    curves.to_csv(out/'six_target_curves.csv',index=False)
    cross.to_csv(out/'six_target_budgets.csv',index=False)
    d = pd.read_csv(r/'ampc_sizes_romeo_long.csv').rename(columns={'pool_size':'dataset_size'})
    ac, ab = budget(d,['library','dataset_size'],[.98])
    compare(ab,pd.read_csv(r/'paper_ampc_two_libs_t098_crossings.csv'),['library','dataset_size'],
            dict(n_train=0,oracle_roc_auc=.000051,acceleration=.051),'Figure 8')
    ac.to_csv(out/'ampc_curves.csv',index=False)
    ab.to_csv(out/'ampc_budgets.csv',index=False)
    c = pd.concat([raw[raw.protein=='CNR1'].assign(screen='1M'),
                   pd.read_csv(r/'budget_scan_10M_cnr1_long.csv').rename(columns={'pool_size':'dataset_size'}).assign(screen='10M'),
                   pd.read_csv(r/'cnr1_bigbudget_sizes_long.csv').rename(columns={'pool_size':'dataset_size'})])
    c = c.drop_duplicates(['screen','dataset_size','budget','seed'])
    c.screen += ' screen'
    cc, cb = budget(c,['screen','dataset_size'],[.98])
    compare(cb,pd.read_csv(r/'paper_cnr1_expanded_crossings.csv'),['screen','dataset_size'],
            dict(n_train=0,acceleration=.0051),'Figure S7')
    cb.to_csv(out/'cnr1_budgets.csv',index=False)
    cc.to_csv(out/'cnr1_curves.csv',index=False)
    ef=pd.read_csv(r/'cnr1_ef_pool9998702.csv')
    n=cb.loc[cb.dataset_size.eq(9998702),'n_train'].item()
    sub=ef[ef.n_train==n].rename(columns={'seed':'rep'}).assign(train_size=int(n))
    check(len(sub)==120 and not sub.duplicated(['rep','cutoff']).any(),'CNR1 repeat coverage')
    cf=summarize(sub)
    ref=pd.read_csv(r/'paper_cnr1_expanded_table.csv')
    compare(cf,ref[ref.method=='Surrogate @0.98'],['cutoff'],
            dict(n_runs=0,EF_mean=.000051,EF_sd=.000051,hits_mean=.000051,hits_sd=.000051),'Figure S7b')
    cf.to_csv(out/'cnr1_enrichment.csv',index=False)
    measured = whole[whole.threshold_frac==.98].set_index('protein').n_train
    ampc = ab[ab.library=='1M']
    measured.loc['AmpC'] = ampc.loc[ampc.dataset_size.idxmax(),'n_train']
    probe(r,out,measured)


def pseudo_auc(oracle,prediction):
    """Definition used in the archived scan, before the target-level regression."""
    y=np.asarray(oracle)
    check(y.ndim==1 and np.isfinite(y).all(),'Invalid probe labels')
    return roc_auc_score(y>=np.quantile(y,1-.0001),prediction)


def probe(r,out,measured):
    # The probe uses held-out *targets*: no AmpC point enters the regression.
    # Within each 1M pool the archived pseudo-AUC is over all scored rows.
    d = pd.read_csv(r/'pseudo_accel_scan_long.csv')
    d = d[d.budget==.001]
    check(not d.duplicated(['protein','seed']).any() and len(d)==70,'Probe repeat coverage')
    check((d.n_train==np.floor(d.pool_size*.001)).all(),'Probe training counts')
    d.to_csv(out/'probe_repeats.csv',index=False)
    x = d.groupby('protein')['pseudo_auc_q0.0001'].median()
    y = np.log10(measured.loc[TARGETS])
    slope, intercept = np.polyfit(x.loc[TARGETS],y,1)
    pearson = np.corrcoef(x.loc[TARGETS],y)[0,1]
    fits = 10**(intercept+slope*x)
    tab = pd.DataFrame({'probe_auc':x,'measured_n_train':measured,'fit':fits,
                        'role':np.where(x.index=='AmpC','test','calibration')})
    tab['suggested'] = np.select([x>=.85,x>=.65,x>=.45],[1000,10000,100000],default=1000000)
    tab['regression_n_req'] = np.rint(fits).astype(int)
    tab.index.name='dataset'
    tab.to_csv(out/'probe.csv')
    compare(tab.loc[TARGETS].reset_index(),pd.read_csv(r/'probe_rule_table.csv'),['dataset'],
            dict(probe_auc=.00051,regression_n_req=0,measured_n_train=0),'Table S10 calibration')
    print(f"Figure 11: slope={slope:.7f}, intercept={intercept:.7f}, r={pearson:.6f}, AmpC={fits['AmpC']:.2f}")


def panel(data,out):
    r=data/'results'
    iv = pd.read_csv(data/'assays/ampc_in_vitro_data.csv').set_index('ZINC ID')
    hist = pd.read_csv(r/'ampc_invitro_compounds.csv').set_index('ZINC ID')
    other = pd.read_csv(data/'assays/AmpC_in_vitro_all_1521_all_scores_and_ranks.csv').set_index('query_id')
    check(len(iv)==1521 and iv.index.is_unique and set(iv.index)==set(other.index)
          and hist.index.is_unique and other.index.is_unique,'Panel ID mismatch')
    check(set(hist.index)==set(iv.index[iv['Ki (uM)']!='HB']),'Invalid assay exclusions')
    check(hist['Ki (uM)'].eq(iv.loc[hist.index,'Ki (uM)']).all(),'Assay values')
    iv['assay_eligible'] = iv['Ki (uM)'].ne('HB')
    iv['consensus_scored'] = other.consensus_score.reindex(iv.index).notna()
    iv['in_prediction_table'] = hist.surrogate_pred.reindex(iv.index).notna()
    iv['in_training_pool'] = hist.seen_in_training.reindex(iv.index).eq(True)
    iv['included'] = (iv.assay_eligible & iv.consensus_scored
                      & iv.in_prediction_table & ~iv.in_training_pool)
    iv['ki_numeric'] = pd.to_numeric(iv['Ki (uM)'],errors='coerce')
    iv.to_csv(out/'panel_membership.csv')
    eligible = iv[iv.included]
    check(len(eligible)==1425,'Unexpected panel size')
    preds = pd.read_csv(r/'ampc_invitro_preds_long.csv')
    d = preds[(preds.label=='consensus') & (preds.model_set=='reps')]
    runs = []
    def metrics(n,rep,s):
        check(s.index.equals(eligible.index) and s.notna().all(),'Panel alignment')
        for q in (400,40,10):
            y = eligible.ki_numeric < q
            runs.append(dict(train_size=n,rep=rep,cutoff=q,n=len(y),hits=int(y.sum()),
                             auc=roc_auc_score(y,s),top100=int(y.loc[s.nlargest(100).index].sum())))
    metrics(0,-1,-eligible['DOCK score (kcal/mol)'])
    for (n,rep),g in d.groupby(['train_size','rep']):
        check(len(g)==1521 and set(g.zinc_id)==set(iv.index) and (g.n_models==5).all(),'Panel repeat')
        metrics(n,rep,g.set_index('zinc_id').prediction.loc[eligible.index])
    x=pd.DataFrame(runs)
    check(len(x)==273,'Expected 90 runs and one DOCK reference')
    x.to_csv(out/'panel_repeats.csv',index=False)
    x.groupby(['train_size','cutoff']).agg(hits=('hits','first'),auc=('auc','mean'),
            sd=('auc','std'),top100=('top100','mean')).to_csv(out/'panel_summary.csv')


def summarize(d):
    return d.groupby(['train_size','cutoff'],as_index=False).agg(
        n_runs=('rep','nunique'),hits_mean=('A_x','mean'),hits_sd=('A_x','std'),
        EF_mean=('EF','mean'),EF_sd=('EF','std'),roc_auc_mean=('roc_auc','mean'),roc_auc_sd=('roc_auc','std'))


def screening(r,out):
    dfs = []
    reference = pd.read_csv(r/'paper_ampc_ef_table.csv')
    for method,files in [('surrogate',['var_perrep_100_500k','var_perrep_1M']),
                         ('surrogate_dock',['dock_perrep'])]:
        d = pd.concat([pd.read_csv(r/f'ampc_1B_ef_{part}.csv') for part in files])
        check(not d.duplicated(['train_size','cutoff','rep']).any(),'Duplicate run')
        sizes=np.floor(d.cutoff.str.rstrip('%').astype(float)*1468863695/100)
        expected=(d.A_x/sizes)*(1468863695/286)
        check(np.allclose(d.EF,expected,rtol=0,atol=.000501),'Full-screen EF denominator')
        a = summarize(d)
        check(a.n_runs.eq(10).all(),'Missing repeats')
        dfs.append(a.assign(method=method))
        ref = reference[(reference.library=='1.47B') & (reference.method==method)]
        compare(a[a.train_size.isin(SIZES)],ref.rename(columns={'train_budget':'train_size'}),
                ['train_size','cutoff'],dict(n_runs=0,EF_mean=.00051,EF_sd=.00051,
                                         hits_mean=.0051,hits_sd=.0051),f'Figure 10 {method}')
    pd.concat(dfs).to_csv(out/'billion.csv',index=False)
    extra=summarize(pd.read_csv(r/'ampc_1B_ef_var_perrep_2p5M_5M.csv'))
    one=pd.read_csv(r/'ampc_1B_ef_by_size_ALL.csv')
    one=summarize(one[one.train_size==10000000].assign(rep=0))
    # Compare sample SD for training sizes with multiple repeats.
    full=pd.concat([dfs[0].drop(columns='method'),extra,one],ignore_index=True)
    ref=pd.read_csv(r/'paper_ampc_1B_trainsize_six_table.csv')
    compare(full,ref,['train_size','cutoff'],dict(n_runs=0,EF_mean=.000051,hits_mean=.000051,
            roc_auc_mean=.000051),'AmpC training-size source')
    compare(full[full.n_runs>1],ref[ref.n_runs>1],['train_size','cutoff'],
            dict(EF_sd=.000051,hits_sd=.000051,roc_auc_sd=.000051),'AmpC replicated SD')
    full.to_csv(out/'ampc_size_series.csv',index=False)
    controls=[]
    for lib,n in [('1M',499),('10M',998)]:
        d=pd.read_csv(r/f'ampc_heldout_ef_perrep_{lib}_b{n}.csv')
        check(len(d)==120 and not d.duplicated(['cutoff','rep']).any(),'Control repeats')
        controls.append(summarize(d).assign(library=lib))
    pd.concat(controls).to_csv(out/'heldout.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    r=args.data/'results'
    panel(args.data,args.out)
    screening(r,args.out)
    scaling(r,args.out)
