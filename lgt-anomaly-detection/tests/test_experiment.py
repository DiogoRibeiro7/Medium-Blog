"""Independent numerical identities and evaluation protocol checks."""
from __future__ import annotations

import unittest
import numpy as np
from experiment import (LENGTH, D, METHODS, LiftDesign, Detector, bures,
                        covariance, lag_pairs, operating_metrics, response,
                        root, simulate, threshold, wilson)


class TestAnomalyDetection(unittest.TestCase):
    """Test geometry, causal block representation, calibration and scoring."""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)

    def test_lag_alignment(self) -> None:
        x = np.arange(2*LENGTH*3, dtype=float).reshape(2,LENGTH,3)
        z = lag_pairs(x)
        self.assertEqual(z.shape, (2,LENGTH-1,D))
        np.testing.assert_array_equal(z[:,:,:3], x[:,1:])
        np.testing.assert_array_equal(z[:,:,3:], x[:,:-1])
        with self.assertRaises(ValueError):
            lag_pairs(x[:,1:])

    def test_context_symmetry_and_spike(self) -> None:
        for p in ('Linear','Nonlinear'):
            c = np.linspace(-3,3,101)
            m,s = response(c,p); rm,rs = response(-c,p)
            np.testing.assert_allclose(m,-rm,atol=1e-14)
            np.testing.assert_array_equal(s,rs)
            n = simulate(p,'normal',np.random.default_rng(10),30)
            a = simulate(p,'context',np.random.default_rng(10),30)
            mean,scale = response(n[:,:,0],p)
            np.testing.assert_allclose(a[:,:,1:],n[:,:,1:]-2*mean)
            sp = simulate(p,'spike',np.random.default_rng(10),30)
            diff=abs(sp[:,:,1]-n[:,:,1])/scale
            np.testing.assert_array_equal((diff>1e-9).sum(axis=1),1)
            np.testing.assert_allclose(diff.max(axis=1),5.)
            np.testing.assert_array_equal(n[:,:,0],sp[:,:,0])
            np.testing.assert_array_equal(n[:,:,2],sp[:,:,2])

    def test_serial_and_cross_mechanisms(self) -> None:
        for p in ('Linear','Nonlinear'):
            # Independently standardise conditional residuals using known simulator law.
            for case,corr,lag in [('normal',.55,0.),('cross',-.55,0.),('serial',.55,.8)]:
                x=simulate(p,case,self.rng,2500)
                m,s=response(x[:,:,0],p); e=(x[:,:,1:]-m)/s[:,:,None]
                np.testing.assert_allclose(e.var(axis=(0,1)),1.,atol=.06)
                self.assertAlmostEqual(float(np.corrcoef(e.reshape(-1,2),rowvar=False)[0,1]),corr,delta=.035)
                for j in range(2):
                    self.assertAlmostEqual(float(np.corrcoef(e[:,1:,j].ravel(),e[:,:-1,j].ravel())[0,1]),lag,delta=.035)

    def test_matrix_geometry(self) -> None:
        s=np.diag([1.,4.,9.]); t=np.diag([4.,9.,16.])
        np.testing.assert_allclose(root(s)@root(s),s)
        np.testing.assert_allclose(root(s,True)@s@root(s,True),np.eye(3))
        self.assertAlmostEqual(float(bures(s,t)),3.)
        self.assertAlmostEqual(float(bures(t,s)),3.)
        self.assertAlmostEqual(float(bures(s,s)),0.)
        a=self.rng.normal(size=(6,6)); s=a@a.T+.1*np.eye(6)
        b=self.rng.normal(size=(6,6)); t=b@b.T+.1*np.eye(6)
        self.assertAlmostEqual(float(bures(s,t)),float(bures(t,s)),places=9)

    def test_lift_ablation(self) -> None:
        z=self.rng.normal(size=(800,D)); design=LiftDesign.fit(z,self.rng)
        blocks=self.rng.normal(size=(5,LENGTH-1,D))
        m,b=design.score(blocks)
        self.assertEqual(m.shape,(5,)); self.assertTrue(np.all(b>=m))
        # Same means but a different empirical covariance in a finite feature space.
        s=np.array([[-1.,0.],[1.,0.]])
        t=np.array([[0.,-1.],[0.,1.]])
        np.testing.assert_array_equal(s.mean(0),t.mean(0))
        self.assertGreater(float(bures(covariance(s,.005),covariance(t,.005))),0.)

    def test_rank_calibration(self) -> None:
        a=np.arange(400,dtype=float).reshape(-1,1)
        self.assertEqual(float(threshold(a)[0]),380.)
        self.assertEqual(int((a>threshold(a)).sum()),19)
        self.assertFalse(bool((threshold(a)>threshold(a))[0]))
        with self.assertRaises(ValueError):
            threshold(a[:5])

    def test_operating_metrics(self) -> None:
        perfect=operating_metrics(np.zeros(20),np.ones(10),.5)
        for k in ('tpr','roc_auc','ap05','precision05'):
            self.assertAlmostEqual(float(perfect[k]),1.)
        self.assertEqual(perfect['fpr'],0.)
        self.assertEqual(perfect['cost05'],0.)
        tied=operating_metrics(np.ones(20),np.ones(10),.5)
        self.assertAlmostEqual(float(tied['roc_auc']),.5)
        self.assertAlmostEqual(float(tied['ap05']),.05)
        self.assertAlmostEqual(float(tied['precision05']),.05)
        self.assertAlmostEqual(float(tied['cost05']),.95)
        lo,hi=wilson(30,600)
        self.assertLess(lo,.05);self.assertGreater(hi,.05)

    def test_fitted_detector_finite_and_blockwise(self) -> None:
        # The same query's scores must not depend on other blocks in the batch.
        model=Detector.fit(simulate('Linear','normal',self.rng,80),11)
        x=simulate('Linear','normal',self.rng,3)
        s=model.scores(x)
        self.assertEqual(s.shape,(3,len(METHODS)))
        self.assertTrue(np.isfinite(s).all())
        np.testing.assert_allclose(s[:1],model.scores(x[:1]),atol=1e-10,rtol=1e-10)
        self.assertTrue(np.all(s[:,0]>=s[:,1]))


if __name__=='__main__':
    unittest.main()
