import unittest

import numpy as np
from scipy.special import rel_entr
from bsc import channel, REF
from model import JointModel


class TestBSC(unittest.TestCase):
    def test_reference(self):
        for p in [.05,.1,.3,.65]:
            v,g,j = channel(p)
            np.testing.assert_allclose(v.sum(1),1)
            np.testing.assert_allclose(v @ REF,[g,1-g,1-g,g])
            for w in (REF,1-REF):
                def information(weight):
                    pair = w[:,None]*v*weight
                    pair /= pair.sum()
                    return rel_entr(pair,pair.sum(0)*pair.sum(1)[:,None]).sum()/np.log(2)
                self.assertAlmostEqual(information(w)-information(1-w),j)

    def test_support(self):
        v,g,_=channel(.1)
        for ids in [[0,3],[1,2],[0,1,3],[0,1,2,3]]:
            m=JointModel(v[ids],g)
            q,w=m.policies()
            np.testing.assert_allclose(v[ids] @ w.detach().numpy(),g,atol=1e-6)
            self.assertEqual(len(q),len(ids))
            if len(ids)==4:
                np.testing.assert_allclose(w.detach().numpy(),g,atol=1e-6)

    def test_degenerate(self):
        for p in [0,.5,1,-1]:
            with self.assertRaises(ValueError):
                channel(p)
