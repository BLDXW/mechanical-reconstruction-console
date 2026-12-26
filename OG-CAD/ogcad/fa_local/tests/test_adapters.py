import tempfile
import unittest
from pathlib import Path
import numpy as np
from ..frame import Frame
from ..adapters import export_render, pointmap_to_depth_z, apply_foreground_mask

class AdapterTests(unittest.TestCase):
    def test_camera_normals_and_extrinsics_roundtrip(self):
        depth=np.ones((1,5,6))
        K=np.array([[10.,0,2.5],[0,10.,2.],[0,0,1.]])
        w2c=np.array([[1.,0,0,-2],[0,-1.,0,0],[0,0,-1.,1.]])
        n=np.zeros((3,5,6)); n[2]=-1
        with tempfile.TemporaryDirectory() as tmp:
            path=export_render(Path(tmp)/'frame.npz',depth_z=depth,K=K,w2c=w2c,view_id='real_capture',normals=n,normal_space='camera')
            f=Frame.load(path,'unused')
            np.testing.assert_allclose(f.c2w[:3,3],[2,0,1])
            np.testing.assert_allclose(f.normals,np.broadcast_to([0,0,1],(5,6,3)))
            np.testing.assert_allclose(pointmap_to_depth_z(f.points,w2c),depth[0])
            self.assertEqual(f.view_id,'real_capture')

    def test_pointmap_invalid_and_behind_camera(self):
        points=np.array([[[0,0,1],[0,0,-1],[np.nan,0,1]]])
        np.testing.assert_array_equal(pointmap_to_depth_z(points,np.eye(4)),[[1,0,0]])

    def test_invalid_normal_space(self):
        with self.assertRaises(ValueError):
            export_render('unused.npz',depth_z=np.ones((5,5)),K=np.eye(3),w2c=np.eye(4),view_id='x',normal_space='OpenGL')

    def test_mask_is_not_free_space(self):
        depth=np.ones((5,6))
        f=Frame(depth,np.eye(3),np.eye(4),'view')
        m=np.ones((5,6),bool);m[:,0]=False
        g=apply_foreground_mask(f,m)
        np.testing.assert_array_equal(g.valid,m)
        np.testing.assert_array_equal(g.depth[:,0],0)
        np.testing.assert_array_equal(g.background_depth[:,0],0)
        np.testing.assert_array_equal(g.confidence[:,0],0)
        np.testing.assert_array_equal(f.depth,depth)
        with self.assertRaises(ValueError):apply_foreground_mask(f,np.ones((3,3),bool))
