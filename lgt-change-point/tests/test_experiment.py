"""Deterministic numerical and monitoring-protocol checks."""
import unittest
import numpy as np
from scipy.spatial.distance import cdist
from experiment import (REF,H,W,CP,TIMES,ALTS,METHODS,RIDGE,Design,simulate,lag_pairs,root,cov,bures,rbf,exact_scores,scores,thresholds,alarms,summarise)


class BenchmarkTests(unittest.TestCase):
    def test_bures_diagonal_and_symmetry(self) -> None:
        a=np.diag([1.,4.]); b=np.diag([9.,1.])
        np.testing.assert_allclose(root(a)@root(a),a)
        self.assertAlmostEqual(float(bures(a,b)),5.)
        c=np.array([[2.,.4],[.4,1.]])
        self.assertAlmostEqual(float(bures(a,c)),float(bures(c,a)),places=12)
        self.assertAlmostEqual(float(bures(c,c)),0.,places=12)

    def test_shift_begins_at_declared_boundary(self) -> None:
        baseline=simulate(np.random.default_rng(42),3,.5,'null')
        for scenario in ALTS:
            x=simulate(np.random.default_rng(42),3,.5,scenario)
            self.assertEqual(x.shape,(3,REF+H,2))
            np.testing.assert_array_equal(x[:,:REF+CP],baseline[:,:REF+CP])
        changed=simulate(np.random.default_rng(42),3,.5,'mean')
        np.testing.assert_allclose(changed[:,REF+CP:,0]-baseline[:,REF+CP:,0],.65)

    def test_lag_pair_alignment(self) -> None:
        x=np.arange((REF+H)*2,dtype=float).reshape(1,-1,2)
        p=lag_pairs(x)
        np.testing.assert_array_equal(p[:,REF-1,:2],x[:,REF])
        np.testing.assert_array_equal(p[:,REF-1,2:],x[:,REF-1])
        self.assertEqual(p.shape,(1,REF+H-1,4))

    def test_exact_discrepancies(self) -> None:
        rng=np.random.default_rng(4)
        a=rng.normal(size=(1,REF-1,4)); b=rng.normal(size=(1,H,4))
        mmd,energy=exact_scores(a,b,1.3)
        x,y=a[0],b[0,:W]
        d=lambda u,v: cdist(u,v,'sqeuclidean')
        self.assertAlmostEqual(mmd[0,0],rbf(d(x,x),1.3).mean()+rbf(d(y,y),1.3).mean()-2*rbf(d(x,y),1.3).mean())
        self.assertAlmostEqual(energy[0,0],2*np.sqrt(d(x,y)).mean()-np.sqrt(d(x,x)).mean()-np.sqrt(d(y,y)).mean())

    def test_lift_contains_same_mean_term(self) -> None:
        design=Design.from_null(.5,np.random.default_rng(6))
        x=simulate(np.random.default_rng(7),2,.5,'null')
        a=scores(x,design)
        self.assertEqual(a.shape,(2,len(TIMES),len(METHODS)))
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.all(a[:,:,0]>=a[:,:,1]-1e-12))
        # Modifying future observations cannot change earlier scores.
        changed=x.copy(); changed[:,REF+W:]+=100
        np.testing.assert_allclose(scores(changed,design)[:,0],a[:,0],atol=1e-10)
        # Ridge stabilises singular feature covariances.
        self.assertAlmostEqual(float(np.linalg.eigvalsh(cov(np.zeros((2,20)),RIDGE)).min()),RIDGE)

    def test_order_statistic_and_strict_alarm(self) -> None:
        cal=np.arange(100,dtype=float)[:,None,None]
        self.assertEqual(thresholds(cal,.05)[0],95.)
        s=np.zeros((3,len(TIMES),1));s[0,1,0]=1;s[1,2,0]=2;s[2,-1,0]=3
        np.testing.assert_array_equal(alarms(s,np.array([1.]))[:,0],[H+1,TIMES[2],H])
        with self.assertRaises(ValueError):
            thresholds(cal[:5],.05)

    def test_restricted_delay_and_early_alarm(self) -> None:
        t=np.repeat(np.array([[CP],[CP+4],[H+1]]),len(METHODS),axis=1)
        r=summarise(t,0.,'mean',np.ones(len(METHODS)))[0]
        self.assertEqual(r['early'],1)
        self.assertEqual(r['eligible'],2)
        self.assertEqual(r['rate'],.5)
        self.assertEqual(r['restricted'],(4+H-CP)/2)
        self.assertEqual(r['conditional_median'],4)


if __name__=='__main__':
    unittest.main()
