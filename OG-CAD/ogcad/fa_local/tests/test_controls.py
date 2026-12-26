"""Reproducible local controls exercising the new production locator functions."""
import unittest
import numpy as np
from ..locator import ViewSupport,fit_pair,model_preference,independent,intersection
from ..geometry import correct,Anchor
from ..candidates import Candidate,merge_candidates

class Tests(unittest.TestCase):
    def setUp(self):
        self.h=.004;self.rng=np.random.default_rng(19);self.p=np.zeros(3);self.N=np.array([[0.,0,1],[1.,0,0]])
        self.cameras=np.array([[-1.,0,1.],[-.5,1,1.],[1,1,1.],[1,-1,1.]])
    def groups(self):
        side=[[],[]];raw=[]
        for i,cam in enumerate(self.cameras):
            q=self.rng.uniform(.0001,.009,80);y=self.rng.uniform(-.009,.009,80)
            A=np.c_[q,y,np.zeros(80)]+self.rng.normal(0,.00003,(80,3));B=np.c_[np.zeros(80),y,q]+self.rng.normal(0,.00003,(80,3))
            for k,X in enumerate([A,B]):side[k].append(ViewSupport(str(i),cam,X,np.tile(self.N[k],(len(X),1)),np.ones(len(X))))
            raw.append(ViewSupport(str(i),cam,np.r_[A,B],np.r_[side[0][-1].normals,side[1][-1].normals],np.ones(len(A)+len(B))))
        return side,raw
    def test_signed_axes_are_geometry_invariant(self):
        g,_=self.groups();p=np.array([.010,0,0]);N=self.N.copy();a,r=fit_pair(p,N,g,self.h,.001,shift=.02);self.assertEqual(r,'ok')
        N[0]*=-1;b,r=fit_pair(p,N,g,self.h,.001,shift=.02);self.assertEqual(r,'ok');np.testing.assert_allclose(a[0],b[0],atol=1e-10);self.assertLess(np.linalg.norm(a[0]),.0002)
    def test_missing_or_duplicate_camera_rejected(self):
        g,_=self.groups();self.assertIsNone(fit_pair(self.p,self.N,[g[0][:1],g[1]],self.h,.001,.02)[0]);x=[ViewSupport(s.view,g[0][0].camera,s.points,s.normals,s.weights) for s in g[0]];self.assertFalse(independent(x,self.p))
    def test_intersection_conditioning(self):self.assertIsNone(intersection(self.p,np.array([[1.,0,0],[.999,.01,0]]),np.zeros(2)))
    def test_holdout_two_plane_beats_smooth_on_wedge(self):
        g,r=self.groups();e=model_preference(r,g,self.N,self.p,self.h);self.assertIsNotNone(e);self.assertLess(e[0]+.025*self.h,e[1]);self.assertLess(e[0],.85*e[1])
    def test_budget_and_source_stratification(self):
        v=np.array([[0,0,0],[.01,0,0],[.02,0,0]]);items=[Candidate(x,self.N,self.h,.8,s) for x,s in zip(v,['vcm_hard','raw','mesh'])];out,rep=merge_candidates([items],v,self.h,2);self.assertEqual(len(out),2);self.assertEqual(rep['budget_rejected'],1);self.assertTrue({c.source for c in out}=={'vcm_hard','raw'})
    def test_empty_anchor_preserves_mesh(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0.]]);f=np.array([[0,1,2]]);vv,ff,_=correct(v,f,[],.01);np.testing.assert_array_equal(v,vv);np.testing.assert_array_equal(f,ff)
if __name__=='__main__':unittest.main(verbosity=2)
