"""The networks and the TRF baseline must fit the same points of the same spectra."""
import unittest
from unittest import mock

import numpy as np
import torch

import pidu.baselines.lma as lma_mod
from pidu.data.preprocess import (WN_RANGES_BY_USECASE, channel_mask, channel_order, select_noised,
                                  system_of, wn_mask)


# Case 2 layout: R on system1 (one channel), complex t on system2 (two channels: Re t, Im t).
WN = {
  'system1': torch.linspace(0.0, 1000.0, 101),
  'system2': torch.linspace(0.0, 100.0, 51),
}


def _tmm_r(params, wn):
  return np.ones_like(np.asarray(wn))


def _tmm_t(params, wn):
  wn = np.asarray(wn)
  return np.ones_like(wn), 2 * np.ones_like(wn)


def _y_case2():
  return {
    'system1': torch.ones(101),
    'system2_0': torch.ones(51),
    'system2_1': 2 * torch.ones(51),
  }


def _network_masks(channels):
  """Masks as the network applies them: built per system, looked up per channel."""
  per_system = {s: wn_mask(WN[s], s) for s in WN}
  return {c: channel_mask(per_system, c) for c in channels}


class TestChannels(unittest.TestCase):
  def test_system_of(self):
    self.assertEqual(system_of('system1'), 'system1')
    self.assertEqual(system_of('system2_0'), 'system2')
    self.assertEqual(system_of('system2_1'), 'system2')

  def test_unknown_channel_raises(self):
    with self.assertRaises(KeyError):
      system_of('system3')
    with self.assertRaises(KeyError):
      system_of('system10')  # not a channel of system1

  def test_missing_mask_raises(self):
    with self.assertRaises(KeyError):
      channel_mask({'system1': None}, 'system2_0')

  def test_channel_order_matches_tmm_wrapper(self):
    wrapper = lma_mod.TmMethodWrapper({'system1': _tmm_r, 'system2': _tmm_t}, backend='numpy')
    simulated = list(wrapper.channels({k: v.numpy() for k, v in WN.items()}, np.zeros((1, 11))))
    y = {'system2_1': 0, 'system1': 0, 'system2_0': 0}
    self.assertEqual(channel_order(wrapper.system_names, y), simulated)

  def test_case1_is_not_masked(self):
    ranges = WN_RANGES_BY_USECASE[1]
    wn = torch.linspace(0.0, 2001.0, 2048)
    self.assertTrue(bool(wn_mask(wn, 'system1', ranges).all()))

  def test_case2_masks_r_and_t(self):
    ranges = WN_RANGES_BY_USECASE[2]
    r = wn_mask(torch.tensor([1.0, 29.9, 30.0, 1000.0]), 'system1', ranges)
    t = wn_mask(torch.tensor([1.0, 2.5, 65.0, 65.1]), 'system2_1', ranges)
    self.assertEqual(r.tolist(), [False, False, True, True])
    self.assertEqual(t.tolist(), [False, True, True, False])

  def test_select_noised(self):
    clean, noised = torch.zeros(5), torch.ones(5)
    y_both = {'system1': torch.stack((clean, noised), dim=-1)}
    self.assertTrue(torch.equal(select_noised(y_both, 'both')['system1'], noised))
    y = {'system1': noised}
    self.assertIs(select_noised(y, 'noised'), y)


class TestSameMaskNetworkAndTrf(unittest.TestCase):
  def _trf_target(self):
    """Run the TRF fit up to the solver and return (target, residual, flat mask)."""
    wrapper = lma_mod.TmMethodWrapper({'system1': _tmm_r, 'system2': _tmm_t}, backend='numpy')
    fitter = lma_mod.LevenbergMarquardt(WN, wrapper, method='trf', backend='numpy', dtype=np.float64)
    params = np.zeros((1, 11))
    mask = np.ones((1, 11))
    mask[0, 0] = 0  # one free parameter
    captured = {}

    def fake_least_squares(fun, x0, args, **kwargs):
      captured['target'] = args[0]
      captured['residual'] = fun(x0, *args)
      raise StopIteration  # the solver itself is not under test

    with mock.patch.object(lma_mod, 'least_squares', fake_least_squares):
      with self.assertRaises(StopIteration):
        fitter.fit(_y_case2(), params, params, mask)
    return captured['target'], captured['residual'], fitter._y_mask_flat

  def test_trf_uses_network_masks(self):
    target, residual, flat = self._trf_target()
    channels = ['system1', 'system2_0', 'system2_1']
    expected = np.concatenate([m.numpy() for m in _network_masks(channels).values()])
    np.testing.assert_array_equal(flat, expected)

    n_points = {c: int(m.sum()) for c, m in _network_masks(channels).items()}
    self.assertEqual(n_points['system2_0'], n_points['system2_1'])
    self.assertLess(n_points['system2_0'], WN['system2'].numel())  # the THz mask removes points
    self.assertEqual(target.size, sum(n_points.values()))
    self.assertEqual(residual.size, target.size)
    np.testing.assert_allclose(residual, 0.0)  # prediction and target masked identically

  def test_trf_rejects_unknown_channel(self):
    wrapper = lma_mod.TmMethodWrapper({'system1': _tmm_r}, backend='numpy')
    fitter = lma_mod.LevenbergMarquardt({'system1': WN['system1']}, wrapper, method='trf',
                                        backend='numpy', dtype=np.float64)
    params, mask = np.zeros((1, 11)), np.ones((1, 11))
    mask[0, 0] = 0
    with self.assertRaises(KeyError):
      fitter.fit({'system1': torch.ones(101), 'system2_0': torch.ones(51)}, params, params, mask)


if __name__ == '__main__':
  unittest.main()
