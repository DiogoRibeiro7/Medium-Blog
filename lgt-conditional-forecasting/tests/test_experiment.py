"""Deterministic checks of the conditional forecasting construction."""
import unittest
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.mixture import GaussianMixture
from experiment import (C,D,H,M, A, CHECKPOINTS, Lift, conditional_gmm, evaluate,
                        fair_energy, flow_checkpoints, local_weights, moments,
                        origins, root, simulate, var_fit)


class ForecastTests(unittest.TestCase):
    def test_origins(self) -> None:
        x=np.arange(2*9*C,dtype=float).reshape(2,9,C)
        q,y=origins(x)
        np.testing.assert_array_equal(q,x[:,[0,4],:].reshape(-1,C))
        np.testing.assert_array_equal(y[0],x[0,1:5].ravel())
        np.testing.assert_array_equal(y[-1],x[1,5:9].ravel())

    def test_weights_and_moments(self) -> None:
        c=np.array([[0.,0.],[1.,0.],[3.,0.]])
        w=local_weights(c,np.zeros(2),2)
        self.assertAlmostEqual(float(w.sum()),1.)
        self.assertGreater(w[0],w[1]); self.assertGreater(w[1],w[2])
        x=np.array([[0.,0.],[2.,4.]])
        m,s=moments(x,np.array([.25,.75]),0.)
        np.testing.assert_allclose(m,[1.5,3.]); np.testing.assert_allclose(s,[[.75,1.5],[1.5,3.]])
        with self.assertRaises(ValueError): moments(x,np.array([.2,.2]),0.)

    def test_bures_map(self) -> None:
        s=np.array([[2.,.4],[.4,1.]])
        t=np.array([[1.,-.3],[-.3,1.5]])
        sh,si=root(s),root(s,True); a=si@root(sh@t@sh)@si
        np.testing.assert_allclose(a@s@a,t,atol=1e-10)
        np.testing.assert_allclose(root(s)@root(s),s,atol=1e-10)

    def test_weighted_lift_descent_and_identity(self) -> None:
        rng=np.random.default_rng(42); target=rng.normal(size=(80,D)); x=rng.normal(1.,1.,size=(96,D))
        w=np.linspace(1.,2.,len(target)); w/=w.sum()
        lift=Lift.build(target,w,target[:24],2.)
        for mean_only in (True,False):
            v=lift.field(x,mean_only).velocity(x)
            self.assertLess(lift.objective(x+1e-3*v,mean_only),lift.objective(x,mean_only))
        same=Lift.build(target,np.full(len(target),1/len(target)),target[:24],2.)
        np.testing.assert_allclose(same.field(target,False).velocity(target),0.,atol=1e-8)

    def test_checkpoint_zero_and_repeatability(self) -> None:
        rng=np.random.default_rng(5); target=rng.normal(size=(80,D)); x=rng.normal(size=(96,D)); z=rng.normal(size=(96,D))
        w=np.full(len(target),1/len(target))
        a=flow_checkpoints(target,w,x,z,19,False); b=flow_checkpoints(target,w,x,z,19,False)
        self.assertEqual(tuple(a),CHECKPOINTS); np.testing.assert_array_equal(a[0],z)
        for j in CHECKPOINTS: np.testing.assert_allclose(a[j],b[j],atol=1e-12)

    def test_scores(self) -> None:
        a=np.ones((M,D)); y=np.ones(D); scores=evaluate(a,y,np.zeros(C))
        for k in ('energy','crps','variogram','width80','rmse','joint_brier'): self.assertAlmostEqual(scores[k],0.)
        self.assertEqual(scores['coverage80'],1.)
        rng=np.random.default_rng(4); a=rng.normal(size=(M,D)); y=rng.normal(size=D)
        expected=np.mean([np.abs(a[:,i]-y[i]).mean()-.5*pdist(a[:,i:i+1]).mean() for i in range(D)])
        self.assertAlmostEqual(evaluate(a,y,np.zeros(C))['crps'],expected)
        self.assertAlmostEqual(fair_energy(a,y),(np.linalg.norm(a-y,axis=1).mean()-.5*pdist(a).mean())/np.sqrt(D))

    def test_var_recovery(self) -> None:
        paths=simulate('VAR',np.random.default_rng(4),100,150)
        beta,_=var_fit(paths); np.testing.assert_allclose(beta[1:],A.T,atol=.04)

    def test_conditional_gaussian(self) -> None:
        rng=np.random.default_rng(7); x=rng.normal(size=(600,C)); coef=np.arange(C*D).reshape(C,D)/20
        y=x@coef+.3*rng.normal(size=(600,D))
        model=GaussianMixture(n_components=1,random_state=1,reg_covar=1e-6).fit(np.column_stack((x,y)))
        q=np.array([.8,-1.]); samples=conditional_gmm(model,q,rng,4000)
        np.testing.assert_allclose(samples.mean(axis=0),q@coef,atol=.07)
        self.assertEqual(samples.shape,(4000,D))


if __name__=='__main__': unittest.main()
