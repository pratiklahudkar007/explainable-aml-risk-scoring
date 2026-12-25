import unittest
import numpy as np
from aml_core import *
class AMLTests(unittest.TestCase):
    def setUp(self): self.df=generate(100,8)
    def test_deterministic(self):
        self.assertTrue(self.df.equals(generate(100,8)))
        self.assertEqual(len(self.df),800)
        self.assertTrue(self.df.transaction_id.is_unique)
    def test_no_account_overlap(self):
        t,v,h=grouped_split(self.df)
        groups=[set(x[GROUP]) for x in (t,v,h)]
        self.assertEqual(sum(map(len,(t,v,h))),len(self.df))
        self.assertTrue(all(not groups[i]&groups[j] for i in range(3) for j in range(i+1,3)))
        self.assertNotIn(TARGET,FEATURES); self.assertNotIn(GROUP,FEATURES)
    def test_review_capacity(self):
        y=[0,1,0,1];s=[.2,.9,.3,.7]
        self.assertEqual(metrics(y,s,2)["true_positives_at_capacity"],2)
        self.assertEqual(metrics(y,s,2)["precision_at_capacity"],1.)
        self.assertEqual(metrics(y,s,2)["recall_at_capacity"],1.)
    def test_input_validation(self):
        for s,k in [([1,2],0),([1,2],3),([np.nan,2],1)]:
            with self.assertRaises(ValueError):top_indices(s,k)
    def test_queue_is_ranked_and_redacted(self):
        data=self.df.head(20).copy()
        def score(x):return np.minimum(x["new_counterparty"].to_numpy()*.5+.1,1)
        queue=queue_with_reasons(data,score(data),score,self.df,4)
        self.assertEqual(len(queue),4);self.assertTrue(queue.risk_score.is_monotonic_decreasing)
        self.assertNotIn(TARGET,queue.columns)
        self.assertTrue((queue.review_status=="needs_human_review").all())
if __name__=="__main__":unittest.main()
