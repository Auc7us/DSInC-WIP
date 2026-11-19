import math
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/vlfm"))
from vlfm.utils.feature_fusion import FusionWindow, per_query_gated_fusion, compute_cosine_similarity


class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.base = F.normalize(torch.randn(32, 256, dtype=torch.float64), dim=-1)
        self.new = F.normalize(torch.randn(32, 256, dtype=torch.float64), dim=-1)

    def fuse(self, b, n):
        return per_query_gated_fusion(b, n, mode="cosine", mu=0.4, beta_g=0.1)

    def test_legacy_equation_unchanged(self):
        expected = self.base + (1 - torch.sigmoid((self.base * self.new).sum(-1, keepdim=True) / 16)) * self.new
        torch.testing.assert_close(per_query_gated_fusion(self.base, self.new), expected)

    def test_gate_increment_independent_of_history_magnitude(self):
        increment = self.fuse(self.base, self.new) - self.base
        for scale in (0.1, 8., 100.):
            torch.testing.assert_close(self.fuse(scale * self.base, self.new) - scale * self.base, increment)

    def test_incoming_magnitude_does_not_change_update(self):
        torch.testing.assert_close(self.fuse(self.base, self.new), self.fuse(self.base, 7 * self.new))

    def test_history_is_not_renormalized(self):
        b = torch.tensor([[3., 0.]], dtype=torch.float64)
        n = torch.tensor([[0., 1.]], dtype=torch.float64)
        result = self.fuse(b, n)
        self.assertEqual(result[0, 0].item(), 3.)
        self.assertGreater(result.norm().item(), 3.)
        self.assertLessEqual((result - b).norm().item(), 1.)

    def test_repeated_agreement_still_retains_all_prior_coefficients(self):
        b = self.base.clone()
        weight = torch.sigmoid(torch.tensor((0.4 - 1.) / 0.1, dtype=torch.float64))
        for _ in range(7):
            b = self.fuse(b, self.base)
        torch.testing.assert_close(b, (1 + 7 * weight) * self.base)

    def test_zero_and_opposing_tokens_are_finite(self):
        zero = torch.zeros_like(self.base)
        for b, n in ((zero, zero), (zero, self.new), (self.base, zero), (self.base, -self.base)):
            self.assertTrue(torch.isfinite(self.fuse(b, n)).all())
        torch.testing.assert_close(self.fuse(self.base, zero), self.base)

    def test_rejects_invalid_calibration(self):
        for mu, beta in ((None, 1), (0, None), (0, 0), (0, -1), (math.nan, 1), (0, math.inf)):
            with self.assertRaises(ValueError):
                per_query_gated_fusion(self.base, self.new, mode="cosine", mu=mu, beta_g=beta)

    def test_half_precision_promoted(self):
        result = self.fuse(self.base.half(), self.new.half())
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isfinite(result).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_cpu(self):
        torch.testing.assert_close(self.fuse(self.base.cuda(), self.new.cuda()).cpu(), self.fuse(self.base, self.new))


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[1., 0.]])
        self.y = torch.tensor([[0., 1.]])

    def window(self, size=3, patience=2):
        return FusionWindow(size, patience, 0.85, "cosine", 0.4, 0.1)

    def step(self, window, feat, score, **kwargs):
        window.accumulate(feat)
        return window.finish_step(score, **kwargs)

    def test_similarity_not_novelty_controls_redundancy(self):
        w = self.window()
        self.step(w, self.x, 0.848)
        self.assertEqual(w.redundant_frames, 0)
        self.step(w, self.x, 0.85)
        self.assertEqual(w.redundant_frames, 1)

    def test_suppressed_window_still_fuses_and_resets_on_time(self):
        w = self.window()
        self.step(w, self.x, 0.99)
        self.step(w, self.y, 0.99)
        self.assertEqual(w.count, 2)
        self.assertGreater(w.fused[0, 1].item(), 0.)
        self.assertIsNone(self.step(w, self.y, 0.99))
        self.assertEqual(w.count, 0)
        self.assertIsNone(w.fused)
        self.assertEqual(w.redundant_frames, 3)
        self.step(w, self.y, 0.)
        torch.testing.assert_close(w.fused, self.y)
        self.assertIsNone(self.step(w, self.y, 0.))
        self.assertIsNotNone(self.step(w, self.y, 0.))

    def test_no_peers_resets_redundancy(self):
        w = self.window()
        self.step(w, self.x, 1.)
        self.step(w, self.x, 1., has_peers=False)
        self.assertEqual(w.redundant_frames, 0)

    def test_first_peer_match_at_boundary_blocks_send_without_patience(self):
        w = self.window(size=3, patience=5)
        self.step(w, self.x, 0., has_peers=False)
        self.step(w, self.x, 0., has_peers=False)
        self.assertIsNone(self.step(w, self.x, 1.))
        self.assertEqual(w.redundant_frames, 1)
        self.assertIsNone(w.fused)

    def test_redundant_frame_stays_local_but_never_enters_later_packet(self):
        w = self.window(size=3)
        self.step(w, self.x, 0.)
        self.step(w, self.y, 1.)
        self.assertGreater(w.fused[0, 1].item(), 0.)
        outgoing = self.step(w, self.x, 0.)
        self.assertIsNotNone(outgoing)
        self.assertEqual(outgoing[0, 1].item(), 0.)
        self.assertGreater(outgoing[0, 0].item(), 0.)

    def test_frozen_observations_do_not_leak_into_first_eligible_packet(self):
        w = self.window(size=2)
        self.step(w, self.x, 0., has_peers=False, sharing_enabled=False)
        outgoing = self.step(w, self.y, 0., has_peers=False)
        torch.testing.assert_close(outgoing, self.y)

    def test_single_frame_window_normalizes_initialization(self):
        w = self.window(size=1)
        torch.testing.assert_close(self.step(w, 5 * self.x, 0.), self.x)
        self.assertIsNone(w.fused)

    def test_disabled_sharing_does_not_extend_window(self):
        w = self.window(size=1)
        self.assertIsNone(self.step(w, self.x, 0., sharing_enabled=False))
        torch.testing.assert_close(self.step(w, self.y, 0.), self.y)

    def test_streams_do_not_share_state(self):
        a, b = self.window(), self.window()
        self.step(a, self.x, 1.)
        self.assertEqual(b.count, 0)
        self.assertEqual(b.redundant_frames, 0)

    def test_invalid_window_configuration_fails_before_first_frame(self):
        for settings in ({"size": 0}, {"patience": 0}, {"mode": "typo"}, {"mode": "cosine"}):
            with self.assertRaises(ValueError):
                FusionWindow(**settings)


class ReplayTests(unittest.TestCase):
    def test_mean_pooling_is_permutation_invariant_and_has_mean_norm(self):
        from tools.analyze_temporal_fusion import replay
        frames = torch.tensor([[[1., 0.]], [[0., 1.]], [[1., 0.]]])
        output, _, _, norms = replay(frames, "mean")
        shuffled = replay(frames.flip(0), "mean")[0]
        torch.testing.assert_close(output, frames.mean(0))
        torch.testing.assert_close(output, shuffled)
        self.assertLessEqual(norms.max().item(), 1.)


class CommunicationAblationTests(unittest.TestCase):
    def test_latest_sends_eighth_frame_without_fusion(self):
        window = FusionWindow(size=8, mode="latest")
        outgoing = None
        for idx in range(8):
            feat = torch.tensor([[float(idx), 1.0]])
            window.accumulate(feat)
            outgoing = window.finish_step(1.0, has_peers=True, sharing_enabled=True)
        torch.testing.assert_close(outgoing, torch.tensor([[7.0, 1.0]]))

    def test_mean_sends_arithmetic_window_mean(self):
        window = FusionWindow(size=8, mode="mean")
        outgoing = None
        frames = []
        for idx in range(8):
            feat = torch.tensor([[float(idx), 1.0]])
            frames.append(feat)
            window.accumulate(feat)
            outgoing = window.finish_step(-1.0, has_peers=False, sharing_enabled=True)
        torch.testing.assert_close(outgoing, torch.stack(frames).mean(0))

    def test_packet_loss_can_drop_all_packets(self):
        from vlfm.chrono_env.communication_manager import FusedFeatureExchangeManager

        manager = FusedFeatureExchangeManager(drop_probability=1.0, seed=1)
        manager.register_agent(1)
        manager.register_agent(2)
        self.assertFalse(manager.push(1, torch.ones(1)))
        self.assertEqual(manager.retrieve(2), [])
        self.assertEqual(manager.stats(), {"attempted": 1, "dropped": 1, "deliveries": 0})


class ConfigurationTests(unittest.TestCase):
    def test_existing_commands_keep_legacy_defaults(self):
        from arguments import get_args
        with patch.object(sys, "argv", ["eval.py"]):
            args = get_args()
        self.assertEqual((args.comm_schedule, args.comm_fusion_mode), ("legacy", "legacy"))

    def test_cosine_mode_requires_explicit_calibration(self):
        from arguments import get_args
        with patch.object(sys, "argv", ["eval.py", "--comm_fusion_mode", "cosine"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                get_args()
        self.assertEqual(error.exception.code, 2)

    def test_gate_and_peer_temperatures_are_independent(self):
        from arguments import get_args
        with patch.object(sys, "argv", ["eval.py", "--comm_schedule", "fixed", "--comm_fusion_mode", "cosine",
                                      "--comm_fusion_mu", ".8", "--comm_fusion_beta", ".1"]):
            args = get_args()
        self.assertEqual(args.comm_fusion_beta, .1)
        self.assertEqual(args.comm_novelty_beta, .003)


class PeerComparisonTests(unittest.TestCase):

    def test_token_norm_does_not_change_the_comparison(self):
        a = F.normalize(torch.randn(32, 256), dim=-1)
        b = F.normalize(torch.randn(32, 256), dim=-1)
        baseline = compute_cosine_similarity(a, b)
        scaled = a.clone()
        scaled[0] *= 50.0
        scaled[1] *= 0.02
        self.assertAlmostEqual(compute_cosine_similarity(scaled, b), baseline, places=5)

    def test_one_loud_token_cannot_dominate_the_verdict(self):
        shared = F.normalize(torch.randn(1, 256), dim=-1)
        a = F.normalize(torch.randn(32, 256), dim=-1)
        b = F.normalize(torch.randn(32, 256), dim=-1)
        a[0] = shared; b[0] = shared
        a[0] *= 100.0
        self.assertLess(compute_cosine_similarity(a, b), 0.2)

    def test_identical_packets_still_score_one(self):
        a = F.normalize(torch.randn(32, 256), dim=-1) * torch.rand(32, 1) * 5
        self.assertAlmostEqual(compute_cosine_similarity(a, a), 1.0, places=5)

    def test_single_token_packets_are_unchanged_by_the_new_form(self):
        a = torch.tensor([[1.0, 0.0]]); b = torch.tensor([[0.848, math.sqrt(1 - 0.848 ** 2)]])
        self.assertAlmostEqual(compute_cosine_similarity(a, b), 0.848, places=5)


class PolicyIntegrationTests(unittest.TestCase):
    def setUp(self):
        from vlfm.policy.itm_policy_DSInC import BaseITMPolicy
        self.policy = object.__new__(BaseITMPolicy)
        p = self.policy
        p._comm_schedule = "fixed"
        p._comm_fusion_mode = "cosine"
        p._comm_fusion_mu, p._comm_fusion_beta = 0.4, 0.1
        p._comm_fuse_window, p._comm_redundant_frame_limit = 2, 2
        p._comm_novelty_threshold, p._comm_novelty_beta = 0.85, 0.003
        p._fusion_windows, p._fuse_state, p._comm_log_frames = {}, {}, {}
        p._comm_embedding_log_dir = ""
        p._comm_observation_step = 0
        p._peer_feats_index = []
        p._robot_id = 1
        p._comm_manager = Mock()
        p._sharing_enabled = lambda: True
        self.x = torch.tensor([[1., 0.]])

    def test_actual_peer_scoring_does_not_confuse_novelty_and_similarity(self):
        p = self.policy
        p._peer_feats_index = [torch.tensor([[0.848, math.sqrt(1 - 0.848 ** 2)]])]
        batch = [[(0.7, self.x)]]
        p._fuse_image_features(batch)
        scored = p._attach_peer_scores(batch)
        self.assertLess(scored[0][0][2], 0.85)
        p._broadcast_fused_features(scored)
        self.assertEqual(p._fusion_windows[(0, 0)].redundant_frames, 0)

    def test_update_orders_fusion_before_retrieval_and_keeps_local_evidence(self):
        p = self.policy
        p._observations_cache = {"value_map_rgbd": [(None, None, None, 0, 1, 1)], "robot_xy": None, "robot_heading": None}
        p._text_prompt, p._target_object = "target_object", "chair"
        p._itm = Mock()
        p._itm.infer.return_value = (0.7, self.x)
        p._value_map = Mock()
        counts = []
        def receive():
            counts.append(p._fusion_windows[(0, 0)].count)
            p._peer_feats_index = [self.x]
        p.retrieve_peer_features = receive
        p._update_value_map()
        p._update_value_map()
        self.assertEqual(counts, [1, 2])
        self.assertEqual(p._value_map.update_map.call_count, 2)
        p._comm_manager.push.assert_not_called()
        self.assertIsNone(p._fusion_windows[(0, 0)].fused)

    def test_legacy_schedule_still_pauses_on_novelty(self):
        p = self.policy
        p._comm_schedule = p._comm_fusion_mode = "legacy"
        batch = [[(0.7, self.x, 0.1)]]
        for _ in range(3):
            p._legacy_fuse_image_features(batch)
        self.assertEqual(p._fuse_state[0][0]['count'], 1)
        p._comm_manager.push.assert_not_called()

    def test_fused_packet_is_rechecked_even_if_each_frame_was_novel(self):
        p = self.policy
        p._peer_feats_index = [self.x]
        views = [torch.tensor([[1., 1.]]) / math.sqrt(2),
                 torch.tensor([[1., -1.]]) / math.sqrt(2)]
        for feature in views:
            batch = [[(0.7, feature)]]
            p._fuse_image_features(batch)
            scored = p._attach_peer_scores(batch)
            self.assertLess(p._peer_similarity_scores[(0, 0)], p._comm_novelty_threshold)
            p._broadcast_fused_features(scored)
        p._comm_manager.push.assert_not_called()
        self.assertEqual(p._fusion_windows[(0, 0)].count, 0)

    def test_novel_packet_still_reaches_peer(self):
        p = self.policy
        p._peer_feats_index = [self.x]
        y = torch.tensor([[0., 1.]])
        for _ in range(2):
            batch = [[(0.7, y)]]
            p._fuse_image_features(batch)
            scored = p._attach_peer_scores(batch)
            p._broadcast_fused_features(scored)
        p._comm_manager.push.assert_called_once()
        self.assertEqual(p._comm_manager.push.call_args.args[1][0, 0].item(), 0.)


if __name__ == "__main__":
    unittest.main()
