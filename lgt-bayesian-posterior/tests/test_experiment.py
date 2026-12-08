"""Deterministic numerical and sampler checks for the posterior benchmark."""
from __future__ import annotations

import unittest
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import norm

from experiment import (D, LINEAR_SD, LINEAR_Y, N, PRIOR_SD, PRED_SD, PRED_W,
                        SQUARE_SD, SQUARE_Y, Lift, Reference, apply_flow, energy,
                        linear_posterior, log_posterior, mcmc_draw, posterior_draw,
                        predictive, reflect, root, split_rhat)


class PosteriorTests(unittest.TestCase):
    """Use independent formulas and fixed-seed simulations, not benchmark fits."""

    def test_gaussian_conditioning(self) -> None:
        m,s=linear_posterior()
        precision=np.eye(D)/PRIOR_SD**2+np.ones((D,D))/LINEAR_SD**2
        np.testing.assert_allclose(s,np.linalg.inv(precision),atol=1e-12)
        np.testing.assert_allclose(m,np.linalg.solve(precision,np.full(D,LINEAR_Y/LINEAR_SD**2)),atol=1e-12)

    def test_nonlinear_normalisation_and_mode(self) -> None:
        r=Reference.build('Nonlinear')
        # Integrate the prior marginal and the marginalised linear likelihood directly.
        def unnormalised(t: float) -> float:
            return float(norm.pdf(t,scale=PRIOR_SD)*norm.pdf(LINEAR_Y,loc=t,scale=np.hypot(PRIOR_SD,LINEAR_SD))*norm.pdf(SQUARE_Y,loc=t*t,scale=SQUARE_SD))
        mass=quad(unnormalised,-4.,0.,epsabs=1e-13)[0]+quad(unnormalised,0.,4.,epsabs=1e-13)[0]
        positive=quad(unnormalised,0.,4.,epsabs=1e-13)[0]/mass
        self.assertAlmostEqual(r.integral(lambda _:1.),1.,places=9)
        self.assertAlmostEqual(1-r.cdf(0,0.),positive,places=8)

    def test_reference_intervals(self) -> None:
        for p in ('Gaussian','Nonlinear'):
            r=Reference.build(p); interval=r.summary()['interval']
            for j in range(D):
                self.assertAlmostEqual(r.cdf(j,interval[0,j]),.05,places=8)
                self.assertAlmostEqual(r.cdf(j,interval[1,j]),.95,places=8)
        r=Reference.build('Gaussian');m,s=linear_posterior()
        expected=ndtr(float(PRED_W@m)/np.sqrt(PRED_W@s@PRED_W+PRED_SD**2))
        self.assertAlmostEqual(r.summary()['predictive_event'],expected,places=9)

    def test_rejection_sampler(self) -> None:
        r=Reference.build('Nonlinear'); exact=r.summary()
        x=posterior_draw('Nonlinear',np.random.default_rng(42),40000)
        np.testing.assert_allclose(x.mean(axis=0),exact['mu'],atol=.04)
        self.assertAlmostEqual(float(np.corrcoef(x,rowvar=False)[0,1]),exact['corr'],delta=.01)
        self.assertAlmostEqual(float(np.mean(x[:,0]>0)),exact['mode'],delta=.015)
        with self.assertRaises(ValueError): posterior_draw('Nonlinear',np.random.default_rng(1),0)

    def test_reflection_and_mcmc(self) -> None:
        x=np.array([[-1.2,.3],[1.5,-.4]])
        np.testing.assert_allclose(reflect(reflect(x)),x,atol=1e-12)
        np.testing.assert_allclose(reflect(x).sum(axis=1),x.sum(axis=1))
        np.testing.assert_allclose(reflect(x)[:,0]**2,x[:,0]**2)
        # Likelihood-preserving proposal still needs the prior-density MH ratio.
        np.testing.assert_allclose(log_posterior(reflect(x))-log_posterior(x),
            -.5*(np.sum(reflect(x)**2,axis=1)-np.sum(x**2,axis=1))/PRIOR_SD**2)
        sample,diag=mcmc_draw(np.random.default_rng(42))
        self.assertEqual(sample.shape,(N,D))
        self.assertTrue(np.isfinite(sample).all())
        self.assertTrue(0<diag['accept']<1)
        self.assertTrue(0<diag['mode_train']<1)

    def test_rhat_separated_chains(self) -> None:
        rng=np.random.default_rng(5); chains=rng.normal(size=(4,100,2))
        np.testing.assert_allclose(split_rhat(chains),1.,atol=.04)
        chains[0]+=5.
        self.assertTrue(np.all(split_rhat(chains)>1.3))

    def test_predictive(self) -> None:
        theta=np.array([[1.,2.],[-1.,2.]])
        np.testing.assert_allclose(predictive(theta,np.zeros_like(theta),'Nonlinear'),[[1.8,1.],[-.2,1.]])
        np.testing.assert_allclose(predictive(theta,np.zeros_like(theta),'Gaussian'),[[1.8,3.],[-.2,1.]])

    def test_bures_and_descent(self) -> None:
        s=np.array([[2.,.4],[.4,1.]]);u=np.array([[1.,-.3],[-.3,3.]])
        a=root(s,True)@root(root(s)@u@root(s))@root(s,True)
        np.testing.assert_allclose(a@s@a,u,atol=1e-10)
        x=np.random.default_rng(1).normal(size=(100,D)); y=x+1.
        lift=Lift.build(y,y[:16],2.); field=lift.field(x,False)
        self.assertLess(lift.objective(x+.01*field.velocity(x),False),lift.objective(x,False))
        np.testing.assert_array_equal(apply_flow(x,[field],0),x)
        self.assertAlmostEqual(energy(x,x),0.)

    def test_identical_lift(self) -> None:
        x=np.random.default_rng(6).normal(size=(80,D))
        lift=Lift.build(x,x[:12],1.)
        self.assertAlmostEqual(lift.objective(x,False),0.,places=9)
        np.testing.assert_allclose(lift.field(x,False).velocity(x),0.,atol=1e-8)


if __name__=='__main__': unittest.main()
