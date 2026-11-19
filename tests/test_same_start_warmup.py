import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class SameStartWarmupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from eval import ChronoITMPolicyV2
        from vlfm.policy.itm_policy_DSInC import ITMPolicyV2
        cls.policy_class = ChronoITMPolicyV2
        cls.parent_class = ITMPolicyV2

    def setUp(self):
        p = object.__new__(self.policy_class)
        p._robot_id = 1
        p._same_start_mode = True
        p._same_start_post_init_steps = 15
        p._done_initializing = False
        p._initialization_end_step = None
        p._num_steps = 0
        self.policy = p

    def finish_initialization(self):
        p = self.policy
        for step in range(25):
            p._num_steps = step
            self.assertFalse(p._sharing_enabled())
            self.assertEqual(p._initialize().item(), 2)
        self.assertTrue(p._done_initializing)
        self.assertEqual(p._initialization_end_step, 25)

    def test_fifteen_completed_steps_after_actual_scan(self):
        self.finish_initialization()
        p = self.policy
        for step in range(25, 40):
            p._num_steps = step
            self.assertFalse(p._sharing_enabled())
        p._num_steps = 40
        self.assertTrue(p._sharing_enabled())

    def test_initialization_must_finish_even_if_absolute_counter_is_large(self):
        p = self.policy
        p._num_steps = 100
        self.assertFalse(p._sharing_enabled())
        p._done_initializing = True
        self.assertFalse(p._sharing_enabled())

    def test_delay_is_relative_to_recorded_initialization_end(self):
        p = self.policy
        p._done_initializing = True
        p._initialization_end_step = 9
        p._num_steps = 23
        self.assertFalse(p._sharing_enabled())
        p._num_steps = 24
        self.assertTrue(p._sharing_enabled())

    def test_zero_delay_still_waits_for_final_initialization_action(self):
        p = self.policy
        p._same_start_post_init_steps = 0
        self.finish_initialization()
        self.assertFalse(p._sharing_enabled())
        p._num_steps = 25
        self.assertTrue(p._sharing_enabled())

    def test_separated_starts_remain_immediately_eligible(self):
        self.policy._same_start_mode = False
        self.assertTrue(self.policy._sharing_enabled())

    def test_episode_reset_clears_previous_eligibility(self):
        self.finish_initialization()
        p = self.policy
        p._num_steps = 40
        self.assertTrue(p._sharing_enabled())
        with patch.object(self.parent_class, "_reset"):
            p._reset()
        self.assertIsNone(p._initialization_end_step)
        self.assertEqual(p._peer_feats_index, [])
        self.assertFalse(p._sharing_enabled())

    def test_peer_retrieval_is_frozen_until_boundary(self):
        self.finish_initialization()
        p = self.policy
        feature = torch.tensor([[1., 0.]])
        p._comm_manager = Mock()
        p._comm_manager.retrieve.return_value = [feature]
        p._peer_feats_index = []
        p._comm_feature_fifo_size = 500
        p._num_steps = 39
        p.retrieve_peer_features()
        p._comm_manager.retrieve.assert_not_called()
        self.assertEqual(p._peer_feats_index, [])
        p._num_steps = 40
        p.retrieve_peer_features()
        p._comm_manager.retrieve.assert_called_once_with(1)
        self.assertIs(p._peer_feats_index[0], feature)

    def test_first_fixed_window_send_is_step_47_and_local_fusion_continues(self):
        p = self.policy
        p._comm_schedule = "fixed"
        p._comm_fusion_mode = "cosine"
        p._comm_fusion_mu, p._comm_fusion_beta = 0.4, 0.1
        p._comm_fuse_window, p._comm_redundant_frame_limit = 8, 5
        p._comm_novelty_threshold, p._comm_novelty_beta = 0.85, 0.003
        p._fusion_windows = {}
        p._peer_feats_index = []
        p._comm_embedding_log_dir = ""
        p._comm_manager = Mock()
        batch = [[(0.7, torch.tensor([[1., 0.]]))]]
        for step in range(48):
            p._num_steps = step
            p._fuse_image_features(batch)
            scored = p._attach_peer_scores(batch)
            self.assertEqual(scored[0][0][2], 1.0)
            p._broadcast_fused_features(scored)
            self.assertEqual(p._comm_manager.push.call_count, int(step == 47))
            self.assertEqual(p._fusion_windows[(0, 0)].count, (step + 1) % 8)
            if step <= 24:
                p._initialize()


class WarmupConfigurationTests(unittest.TestCase):

    def test_negative_delay_is_rejected(self):
        from arguments import get_args
        with patch.object(sys, "argv", ["eval.py", "--comm_same_start_post_init_steps", "-1"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                get_args()


if __name__ == "__main__":
    unittest.main()
