"""Short CPU run, including a partial final evaluation interval."""
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiment import train


class TestDiagnostics(unittest.TestCase):
    def test_training(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = SimpleNamespace(width=8, steps=3, warmup=4, critic_steps=2,
                                   batch=32, eval_batch=64, eval_every=2, plot_every=2,
                                   mine_lr=.001, x_lr=.0003, w_lr=.001, out=folder)
            train('V1', args, 42, 'cpu')
            with (folder / 'V1_mine.csv').open() as stream:
                log = list(csv.DictReader(stream))
            self.assertEqual([int(r['step']) for r in log], [0]*4+[1,1,2,2,3,3])
            for r in log:
                self.assertAlmostEqual(float(r['dv_batch_bit']), -float(r['loss_nat']) / np.log(2))
            data = np.genfromtxt(folder / 'V1_trace.csv', names=True, delimiter=',')
            np.testing.assert_array_equal(data['update'], [4, 8, 10])
            self.assertTrue(np.all(data['dv_eval'] <= data['true_xy'] + 1e-10))
            self.assertTrue((folder / 'V1_dashboard.png').read_bytes().startswith(b'\x89PNG'))
