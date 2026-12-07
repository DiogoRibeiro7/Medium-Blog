"""Deterministic checks of the data generator, geometry and evaluation."""
import unittest
import numpy as np

from experiment import (C, D, T, Lift, Representation, block_generate, dwell,
                        energy, flat, root, simulate, temporal_summary, var_fit)


class TestGeometry(unittest.TestCase):
    def test_root(self) -> None:
        a = np.array([[2., .3], [.3, 1.]])
        r = root(a)
        q = root(a, inverse=True)
        np.testing.assert_allclose(r@r, a, atol=1e-12)
        np.testing.assert_allclose(q@a@q, np.eye(2), atol=1e-12)

    def test_jacobian_and_metric(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2,D))
        u = rng.normal(size=x.shape)
        rep = Representation(True)
        _, j = rep.evaluate(x,jacobian=True)
        self.assertIsNotNone(j)
        assert j is not None
        plus,_ = rep.evaluate(x+1e-6*u)
        minus,_ = rep.evaluate(x-1e-6*u)
        np.testing.assert_allclose((plus-minus)/2e-6,(j@u[:,:,None])[:,:,0],atol=2e-8)
        # Raw coordinates alone guarantee a uniformly positive full metric.
        self.assertGreaterEqual(float(np.linalg.eigvalsh(np.swapaxes(j,1,2)@j).min()),1/D-1e-12)

    def test_bures_velocity_and_descent(self) -> None:
        rng = np.random.default_rng(21)
        x,y = rng.normal(size=(40,D)),rng.normal(loc=.6,size=(40,D))
        for temporal in (False,True):
            with self.subTest(temporal=temporal):
                lift = Lift.build(Representation(temporal),y,np.arange(12),1.2,1e-4)
                self.assertAlmostEqual(lift.objective(y),0.,places=8)
                np.testing.assert_allclose(lift.stage(y).velocity(y),0.,atol=1e-7)
                v = lift.stage(x).velocity(x)
                self.assertLess(lift.objective(x+1e-3*v),lift.objective(x))


class TestSimulation(unittest.TestCase):
    def test_var_recovery(self) -> None:
        x=simulate('VAR',np.random.default_rng(123),600)
        self.assertEqual(x.shape,(600,T,C))
        beta,_=var_fit(x)
        np.testing.assert_allclose(beta[1:],np.array([[.72,-.18],[.24,.62]]),atol=.045)

    def test_block_contiguity(self) -> None:
        train=np.arange(3*T*C,dtype=float).reshape(3,T,C)
        out=block_generate(train,np.random.default_rng(8),10,8)
        for i in range(0,T,8):
            np.testing.assert_array_equal(np.diff(out[:,i:i+8,0],axis=1),2.)
            np.testing.assert_array_equal(out[:,i:i+8,1]-out[:,i:i+8,0],1.)

    def test_metrics_and_sign_proxy(self) -> None:
        x=simulate('Switching',np.random.default_rng(30),30)
        self.assertAlmostEqual(energy(flat(x),flat(x)),0.,places=12)
        s=temporal_summary(x)
        self.assertTrue(np.all((s['coherence']>=0)&(s['coherence']<=1+1e-12)))
        positive=np.ones((2,T,C))
        occupancy,runs=dwell(positive,0.)
        self.assertEqual(occupancy,1.)
        np.testing.assert_array_equal(runs,[0,0,0,0,0,1])


if __name__ == '__main__':
    unittest.main()
