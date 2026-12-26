import unittest
import numpy as np
from ogcad.curves import chains,fit

class IntegrationTests(unittest.TestCase):
 def test_line(self):
  p=np.array([[0,0,0],[1,0,0],[2,0,0.]])
  kind,q=fit(p,1e-6); self.assertEqual(kind['type'],'line'); np.testing.assert_allclose(q,p)
 def test_circle(self):
  t=np.linspace(0,2*np.pi,20); p=np.column_stack([2*np.cos(t),2*np.sin(t),np.zeros_like(t)])
  kind,q=fit(p,1e-6); self.assertEqual(kind['type'],'circle'); self.assertAlmostEqual(kind['radius'],2)
 def test_reject_nonplanar(self):
  p=np.random.default_rng(0).normal(size=(20,3)); kind,q=fit(p,1e-6); self.assertIsNone(kind)
 def test_junction(self):
  edges=np.array([[0,1],[1,2],[1,3],[3,4]]); paths=chains(edges)
  recovered=[tuple(sorted(e)) for path in paths for e in zip(path,path[1:])]
  self.assertEqual(sorted(recovered),sorted(map(tuple,edges))); self.assertEqual(len(paths),3)
 def test_closed_loop(self):
  paths=chains(np.array([[0,1],[1,2],[2,0]])); self.assertEqual(len(paths),1); self.assertEqual(paths[0][0],paths[0][-1])
if __name__=='__main__': unittest.main()
