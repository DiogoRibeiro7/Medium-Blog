"""Deterministic tests for loss simulation, tail scores and transport."""
from __future__ import annotations

import unittest
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm, t

from experiment import (ALPHAS, CORR, DF, Lift, WEIGHTS, apply_flow, components,
                        copula_sample, empirical_risk, energy, exact_risk,
                        fz_score, rank_correlation, root, simulate)


class RiskTests(unittest.TestCase):
    """Independent numerical checks of the primary risk calculations."""

    def test_fractional_empirical_es(self) -> None:
        x = np.array([1.,2.,3.,4.])
        self.assertEqual(empirical_risk(x,.75),(3.,4.))
        q,e = empirical_risk(x,.625)
        self.assertEqual(q,3.)
        self.assertAlmostEqual(e,5.5/1.5)

    def test_student_risk(self) -> None:
        _,_,scatter,_ = components('Student')[0]
        scale = np.sqrt(WEIGHTS@scatter@WEIGHTS)
        for alpha in ALPHAS:
            q,e = exact_risk('Student',alpha)
            self.assertAlmostEqual(q,scale*t.ppf(alpha,DF),places=9)
            integral = quad(lambda x: x*t.pdf(x/scale,DF)/scale,q,np.inf,epsabs=1e-10)[0]
            self.assertAlmostEqual(e,integral/(1-alpha),places=7)

    def test_mixture_risk(self) -> None:
        parts = components('Stress mixture')
        for alpha in ALPHAS:
            q,e = exact_risk('Stress mixture',alpha)
            prob,partial = 0.,0.
            for p,mu,scatter,df in parts:
                m,s = mu@WEIGHTS,np.sqrt(WEIGHTS@scatter@WEIGHTS)
                distribution = norm(loc=m,scale=s) if df is None else t(df,loc=m,scale=s)
                prob += p*distribution.sf(q)
                partial += p*quad(lambda x:x*distribution.pdf(x),q,np.inf,epsabs=1e-10)[0]
            self.assertAlmostEqual(prob,1-alpha,places=10)
            self.assertAlmostEqual(e,partial/(1-alpha),places=7)

    def test_fz_population_optimum(self) -> None:
        # Deterministic near-population normal quantiles rather than a noisy MC comparison.
        alpha=.95
        x=norm.ppf((np.arange(100000)+.5)/100000)
        q=norm.ppf(alpha); e=norm.pdf(q)/(1-alpha)
        s=fz_score(x,q,e,alpha)
        self.assertLess(s,fz_score(x,q+.3,e,alpha))
        self.assertLess(s,fz_score(x,q,e*1.3,alpha))
        with self.assertRaises(ValueError):
            fz_score(x,q,-1.,alpha)

    def test_simulator_covariance(self) -> None:
        # Gaussian scale mixture has the specified covariance, not the t scatter.
        x=simulate('Student',np.random.default_rng(42),60000)
        _,_,scatter,df=components('Student')[0]
        np.testing.assert_allclose(np.cov(x,rowvar=False),scatter*df/(df-2),atol=.10)
        self.assertEqual(x.shape,(60000,4))
        with self.assertRaises(ValueError):
            simulate('Student',np.random.default_rng(42),0)

    def test_copula_margins_and_correlation(self) -> None:
        params=np.tile([5.,0.,1.],(4,1))
        for df in (None,4.5):
            x=copula_sample(params,CORR,np.random.default_rng(9),20000,df)
            np.testing.assert_allclose(np.quantile(x,.95,axis=0),t.ppf(.95,5),atol=.12)
            np.testing.assert_allclose(rank_correlation(x),CORR,atol=.035)

    def test_bures_map_and_descent(self) -> None:
        rng=np.random.default_rng(1)
        s=np.array([[2.,.4],[.4,1.]])
        u=np.array([[1.,-.3],[-.3,3.]])
        a=root(s,True)@root(root(s)@u@root(s))@root(s,True)
        np.testing.assert_allclose(a@s@a,u,atol=1e-10)
        x=rng.normal(size=(100,4)); y=x+1.
        lift=Lift.build(y,y[:16],2.)
        f=lift.field(x,False)
        self.assertLess(lift.objective(x+.01*f.velocity(x),False),lift.objective(x,False))
        np.testing.assert_array_equal(apply_flow(x,[f],0),x)
        self.assertAlmostEqual(energy(x,x),0.)

    def test_identical_lift(self) -> None:
        x=np.random.default_rng(6).normal(size=(80,4))
        lift=Lift.build(x,x[:12],1.)
        self.assertAlmostEqual(lift.objective(x,False),0.,places=9)
        np.testing.assert_allclose(lift.field(x,False).velocity(x),0.,atol=1e-8)


if __name__=='__main__':
    unittest.main()
