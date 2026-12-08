"""Independent numerical, experimental design and metric checks."""
from __future__ import annotations

import unittest
from itertools import product
import numpy as np
from scipy.spatial.distance import cdist
from experiment import (BUDGETS, DIMS, PROCESSES, RANKS, RIDGES, SEEDS, SIZES,
                        WIDTHS, MODE_MASS, choose, evaluate, factorial_effects,
                        simulate)
from flow import Lift, checkpoints, energy, root


class TestRegularisation(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(42)
        self.x = self.rng.normal(size=(64,2))
        self.y = self.rng.normal(size=(64,2))+.4

    def test_simulator(self) -> None:
        for p in PROCESSES:
            x=simulate(p,self.rng,20000,8)
            self.assertEqual(x.shape,(20000,8))
            self.assertLess(abs(float((x[:,0]>0).mean())-(.5 if p=='Gaussian' else MODE_MASS)),.015)
            self.assertLess(float(np.max(abs(np.corrcoef(x,rowvar=False)[0,2:]))),.03)
        with self.assertRaises(ValueError):
            simulate('Mixture',self.rng,10,1)

    def test_bures_map_and_descent(self) -> None:
        lift=Lift.build(self.y,self.y[:12],1.,1e-5)
        _,s=lift.source(self.x)
        sh,si=root(s),root(s,True)
        a=si@root(sh@lift.st@sh)@si
        np.testing.assert_allclose(a@s@a,lift.st,atol=1e-9)
        step=lift.field(self.x,False)
        self.assertLess(lift.objective(self.x+.001*step.velocity(self.x),False),lift.objective(self.x,False))

    def test_mean_only_ridge_irrelevance(self) -> None:
        low=Lift.build(self.y,self.y[:12],1.,1e-5)
        high=Lift.build(self.y,self.y[:12],1.,1e-2)
        self.assertEqual(low.objective(self.x,True),high.objective(self.x,True))
        np.testing.assert_array_equal(low.field(self.x,True).velocity(self.x),high.field(self.x,True).velocity(self.x))
        self.assertGreater(np.linalg.norm(low.field(self.x,False).velocity(self.x)-high.field(self.x,False).velocity(self.x)),1e-6)

    def test_checkpoint_prefix_and_independent_release(self) -> None:
        perms=np.stack([self.rng.permutation(len(self.y)) for _ in range(4)])
        a=checkpoints(self.y,self.x,self.x,self.x,perms,12,1.,1e-4,False,(2,4))
        b=checkpoints(self.y,self.x,self.x,self.x+3,perms,12,1.,1e-4,False,(2,4))
        for k in (2,4):
            np.testing.assert_array_equal(a[k].probe,b[k].probe)
            self.assertEqual(a[k].accepted,b[k].accepted)
            self.assertLessEqual(a[k].accepted,k)
            self.assertFalse(np.allclose(a[k].release,b[k].release))
        short=checkpoints(self.y,self.x,self.x,self.x,perms[:2],12,1.,1e-4,False,(2,))
        np.testing.assert_array_equal(a[2].release,short[2].release)

    def test_matched_energy_gap(self) -> None:
        test=np.vstack((self.y,self.y+1))
        m=evaluate(self.x,self.x,test,np.zeros(2),np.ones(2),'Gaussian',.01)
        self.assertAlmostEqual(m['train_energy'],0.)
        self.assertAlmostEqual(m['matched_test_energy'],energy(self.x,self.y))
        self.assertAlmostEqual(m['gap'],m['matched_test_energy']-m['train_energy'])
        self.assertAlmostEqual(m['test_energy'],energy(self.x,test))

    def test_exact_copy_membership_control(self) -> None:
        m=evaluate(self.x,self.x,self.y,np.zeros(2),np.ones(2),'Gaussian',.01)
        self.assertEqual(m['close'],1.)
        self.assertEqual(m['exact'],1.)
        self.assertEqual(m['mia_auc'],1.)
        self.assertGreater(float(cdist(self.x,self.y).min()),0.)

    def test_validation_selection(self) -> None:
        rows=[dict(family='Gaussian',attempts=0,rank=0,validation_energy=.1,test_energy=0.),
              dict(family='LGT',attempts=4,rank=12,validation_energy=.08,test_energy=10.),
              dict(family='LGT',attempts=16,rank=12,validation_energy=.09,test_energy=.001)]
        self.assertEqual(choose(rows,'LGT',False)['attempts'],4)
        self.assertEqual(choose(rows,'LGT',True)['attempts'],16)
        rows[1]['validation_energy']=.11; rows[2]['validation_energy']=.12
        self.assertEqual(choose(rows,'LGT',False)['attempts'],0)

    def test_factorial_contrast(self) -> None:
        rows=[]
        for p,d,n,seed,k,ridge,rank,width in product(PROCESSES,DIMS,SIZES,SEEDS,BUDGETS,RIDGES,RANKS,WIDTHS):
            a=1 if ridge==RIDGES[1] else -1; b=1 if rank==RANKS[1] else -1
            c=1 if width==WIDTHS[1] else -1
            val=7+2*a+3*a*c+4*a*b*c
            rows.append(dict(process=p,dimension=d,n_train=n,seed=seed,attempts=k,
                             ridge=ridge,rank=rank,width=width,family='LGT',
                             **{m:val for m in ('test_energy','train_energy','gap','mode_error','close','mia_auc')}))
        effects=factorial_effects(rows)
        self.assertEqual(len(effects),840)
        expected={'ridge':4,'rank':0,'width':0,'ridge*rank':0,'ridge*width':6,
                  'rank*width':0,'ridge*rank*width':8}
        for r in effects:
            self.assertEqual(r['test_energy'],expected[r['contrast']])
        with self.assertRaises(ValueError):
            factorial_effects(rows[:-1])


if __name__=='__main__':
    unittest.main()
