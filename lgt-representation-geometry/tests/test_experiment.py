"""Independent numerical identities and protocol checks for adaptive geometry."""
from __future__ import annotations

import unittest
import numpy as np
from experiment import (BLOCKS, BLOCK_N, WIDTHS, Candidate, accept_step,
                        build_candidate, choose, discrimination,
                        discrimination_blocks, evaluate, requested_width,
                        select_candidate, simulate)
from flow import Geometry, Lift, Step, geometry, root, rbf


class TestGeometry(unittest.TestCase):
    """Check the mathematical ratio, descent and separation of fit/evaluation."""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)
        self.x = self.rng.normal(size=(80,3))
        self.y = self.rng.normal(loc=.5,scale=1.2,size=(100,3))
        self.landmarks = self.y[:16]

    def test_single_landmark_analytic_ratio(self) -> None:
        step=Step(np.array([[0.,0.]]),2.,np.array([3.]),np.zeros((1,1)),1.)
        x=np.array([[2.,0.],[0.,0.]])
        g=geometry(step,x)
        self.assertAlmostEqual(g.desired,9.)
        self.assertAlmostEqual(g.projected,4.5*np.exp(-1.))
        self.assertAlmostEqual(g.ratio,.5*np.exp(-1.))
        zero=Step(step.landmarks,step.sigma,np.zeros(1),step.c,1.)
        self.assertEqual(geometry(zero,x),Geometry(0.,0.,0.))

    def test_bures_map_and_projection_bound(self) -> None:
        for w in WIDTHS:
            lift=Lift.build(self.y,self.landmarks,w,1e-3)
            _,s=lift.source(self.x);sh,si=root(s),root(s,True)
            a=si@root(sh@lift.st@sh)@si
            np.testing.assert_allclose(a@s@a,lift.st,atol=1e-9)
            for mean_only in (True,False):
                g=geometry(lift.field(self.x,mean_only),self.x)
                self.assertGreaterEqual(g.projected,0.)
                self.assertLessEqual(g.projected,g.desired+1e-10)
                self.assertTrue(0.<=g.ratio<=1.)

    def test_directional_derivative(self) -> None:
        # The finite-coordinate objective's derivative uses the full RBF metric.
        for mean_only in (True,False):
            c=build_candidate(self.y,self.landmarks,self.x,1.,1.,mean_only)
            b=c.field.velocity(self.x); eps=1e-5
            derivative=(c.lift.objective(self.x+eps*b,mean_only)-c.lift.objective(self.x-eps*b,mean_only))/(2*eps)
            np.testing.assert_allclose(derivative,-c.geom.projected,rtol=2e-5,atol=1e-9)
            step,before,after,_=accept_step(c,self.x,mean_only)
            self.assertIsNotNone(step);self.assertLessEqual(after,before+1e-12)

    def test_gram_norm_and_rbf_projection(self) -> None:
        c=build_candidate(self.y,self.landmarks,self.x,1.,.5,False)
        f=c.field; k=rbf(self.x,self.landmarks,f.sigma); a=f.a+k@f.c.T
        gram=rbf(f.landmarks,f.landmarks,f.sigma)
        expected=np.mean([v@gram@v for v in a]); self.assertAlmostEqual(c.geom.desired,expected)
        # Differentiate kernel evaluations holding the prescribed coefficients fixed.
        eps=1e-6; x=self.x[:1]; direction=np.array([[.2,-.4,.7]])
        derivative=((rbf(x+eps*direction,f.landmarks,f.sigma)-rbf(x-eps*direction,f.landmarks,f.sigma))/(2*eps))@a[0]
        np.testing.assert_allclose(derivative,(f.velocity(x)*direction).sum()/f.sigma**2,atol=1e-8)

    def test_adaptive_rules(self) -> None:
        c=build_candidate(self.y,self.landmarks,self.x,1.,1.,False)
        # High ratio with almost no desired displacement versus useful candidates.
        a=[Candidate(.2,c.lift,c.field,Geometry(1.,.3,.3)),
           Candidate(.5,c.lift,c.field,Geometry(.8,.4,.5)),
           Candidate(1.,c.lift,c.field,Geometry(.01,.009,.9)),
           Candidate(2.,c.lift,c.field,Geometry(2.,.45,.225))]
        self.assertEqual(select_candidate(a,'Ratio').width,1.)
        self.assertEqual(select_candidate(a,'Guarded ratio').width,.2)
        self.assertEqual(select_candidate(a,'Projected power').width,2.)
        self.assertEqual([requested_width('Annealed LGT',i) for i in (1,4,5,8,9,12)],[1.,1.,.5,.5,.2,.2])

    def test_discrimination_and_marginals(self) -> None:
        blocks=discrimination_blocks('Gaussian',self.rng,3,np.zeros(3),np.ones(3))
        self.assertEqual(blocks[0].shape,(BLOCKS,BLOCK_N,3))
        # Alternative uses independent second-coordinate population draws.
        self.assertLess(abs(np.corrcoef(blocks[2].reshape(-1,3),rowvar=False)[0,1]),.12)
        self.assertGreater(np.corrcoef(blocks[0].reshape(-1,3),rowvar=False)[0,1],.5)
        self.assertLess(abs(blocks[2][:,:,1].mean()),.12)
        c=build_candidate(self.y,self.landmarks,self.x,1.,1.,False)
        auc,s0,s1=discrimination(c.lift,blocks)
        self.assertTrue(0<=auc<=1 and s0>=0 and s1>=0)

    def test_selection_validation_only(self) -> None:
        rows=[dict(method='Gaussian',attempts=0,validation_energy=.1,test_energy=.3),
              dict(method='Ratio',attempts=4,validation_energy=.11,test_energy=.01),
              dict(method='Fixed 1',attempts=8,validation_energy=.08,test_energy=.4)]
        self.assertEqual(choose(rows,'Ratio')['method'],'Gaussian')
        self.assertEqual(choose(rows,'Fixed best')['method'],'Fixed 1')

    def test_projected_and_global_energy(self) -> None:
        train=simulate('Mixture',self.rng,100,8); test=simulate('Mixture',self.rng,100,8)
        m=evaluate(train,train,test,np.zeros(8),np.ones(8),'Mixture',.1)
        self.assertAlmostEqual(m['exact'],1.);self.assertAlmostEqual(m['close'],1.)
        self.assertAlmostEqual(m['train_energy'],0.)
        a=evaluate(train[:,:2],train[:,:2],test[:,:2],np.zeros(2),np.ones(2),'Mixture',.1)
        self.assertAlmostEqual(m['structured_energy'],a['test_energy'])

    def test_linear_moment_blindness(self) -> None:
        # Identical first two moments, different empirical distributions.
        a=np.array([[-1.],[1.]])
        b=np.array([[-np.sqrt(2.)],[0.],[0.],[np.sqrt(2.)]])
        self.assertAlmostEqual(a.mean(),b.mean());self.assertAlmostEqual(a.var(),b.var())
        self.assertNotEqual(float(np.mean(a==0)),float(np.mean(b==0)))


if __name__=='__main__': unittest.main()
