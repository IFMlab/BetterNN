import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_analysis import budget, pseudo_auc
from lib.metrics import acquired_crossing, sustained_crossing
from paper_ranks import extract
from paper_controls import subpool, strata, choose


class TestPaper(unittest.TestCase):
    def test_acquisition(self):
        labels=np.array([0,1,1,2,2,2,3,3,3,3])
        m=labels==1
        self.assertEqual(int(m[subpool(m,5)].sum()),2)
        rows=choose(strata(labels),8,100)
        self.assertEqual(len(set(rows)),8)
        self.assertTrue(np.all(rows[1:]>rows[:-1]))
        for n in [2,8]:
            a=np.random.RandomState(1000).choice(10,n,replace=False)
            b=np.random.RandomState(1000).choice(10,9,replace=False)
            np.testing.assert_array_equal(a,b[:n])

    def test_pseudo_auc_uses_oracle_quantile_including_ties(self):
        y=np.arange(10000.)
        y[-1]=y[-2]
        self.assertEqual(pseudo_auc(y,y),1.)
        self.assertEqual(pseudo_auc(y,-y),0.)
        self.assertEqual(pseudo_auc(y,np.ones_like(y)),.5)

    def test_fraction_and_count_are_not_interchangeable(self):
        for count in (1000,999):
            frame=pd.DataFrame({'budget':[.001]*10,'seed':range(10),
                                'n_train':[count]*10,'binder_auc':[.96]*10})
            self.assertEqual(acquired_crossing(frame,.9),(.001,count))
        with self.assertRaises(ValueError):
            sustained_crossing([.98],[.001],.9)

    def test_repeat_identity(self):
        frame=pd.DataFrame({'budget':[.001]*2,'seed':[0,0],'n_train':[1000]*2,'binder_auc':[.98]*2})
        with self.assertRaises(ValueError):
            acquired_crossing(frame,.9)

    def test_lower_band_and_sustained_crossing(self):
        records=[]
        for n,vals in [(10,[.999]*10),(20,[.942,.999]*5),(30,[.989]*10)]:
            for i,v in enumerate(vals):
                records.append(('A',1000,n/1000,n,i,v,1.))
        df=pd.DataFrame(records,columns=['protein','dataset_size','budget','n_labeled','seed',
                                        'binder_roc_auc','boltz_oracle_auc'])
        _,s=budget(df,['protein','dataset_size'],[.90,.95,.98,1.])
        self.assertEqual(s.n_train[:3].tolist(),[10,30,30])
        self.assertTrue(np.isnan(s.n_train.iloc[3]))

    def test_rescoring_only_changes_order_inside_block(self):
        args=(np.array([4.,3.,2.,1.]),np.array([False,True,True,False]),np.arange(4),
              np.array([.1,.8,1.,.2]),'TEST','rescored',100)
        self.assertEqual(extract(*args,50,True)['rank'].tolist(),[1,3])
        self.assertEqual(extract(*args)['rank'].tolist(),[2,3])


if __name__=='__main__':
    unittest.main()
