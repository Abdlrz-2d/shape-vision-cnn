import unittest
import app as a


class Tests(unittest.TestCase):
    def test_patches(self):
        self.assertEqual(a.patches(a.dataset(2, 2)[0]).shape, (2,196,9))

    def test_generalization(self):
        model = a.train(*a.dataset(256, 1))
        x, y = a.dataset(100, 7)
        p = a.forward(a.patches(x), *model)[0]
        a.np.testing.assert_allclose(p.sum(1), 1)
        self.assertGreater((p.argmax(1)==y).mean(), .9)
