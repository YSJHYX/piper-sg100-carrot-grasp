"""CPU checks for projection cases that can produce plausible but wrong images."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from camera_preview import clip_depth, pinhole_raster


class ProjectionTests(unittest.TestCase):
    def test_depth_order_uses_ray_intersection_not_linear_camera_z(self):
        screen = np.array([[0., 0.], [8., 0.], [0., 8.]])
        triangles = np.stack([screen, screen])
        z = np.array([[1., 4., 4.], [2.2, 2.2, 2.2]])
        colors = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)
        _, actors = pinhole_raster(triangles, 1/z, colors, np.array([1, 2], dtype=np.int32), 8, 8)
        # Independently intersect the pixel ray with the first triangle plane.
        vertices = np.column_stack([screen*z[0, :, None], z[0]])
        normal = np.cross(vertices[1]-vertices[0], vertices[2]-vertices[0])
        ray = np.array([2.5, 2.5, 1.])
        ray_depth = float(normal@vertices[0]/(normal@ray))
        self.assertAlmostEqual(ray_depth, 1.8823529411764706)
        self.assertLess(ray_depth, 2.2)
        self.assertEqual(actors[2, 2], 1)

    def test_near_plane_crossing_is_clipped_not_discarded(self):
        triangle = np.array([[0., 0., .005], [1., 0., .02], [0., 1., .02]])
        clipped = clip_depth(triangle, .01, 1.)
        self.assertEqual(len(clipped), 2)
        self.assertTrue((np.array(clipped)[:, :, 2] >= .01-1e-12).all())

    def test_triangle_beyond_far_plane_is_absent(self):
        triangle = np.array([[0., 0., 2.], [1., 0., 2.], [0., 1., 2.]])
        self.assertEqual(clip_depth(triangle, .01, 1.), [])


if __name__ == '__main__':
    unittest.main()
