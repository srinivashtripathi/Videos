import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import episode_identity


class EpisodeIdentityTests(unittest.TestCase):
    def test_identity_survives_recovery_and_blocks_prior_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            identity = episode_identity.initialize(path, "")
            self.assertEqual(episode_identity.initialize(path, "123"), identity)
            response = SimpleNamespace(raise_for_status=Mock(), json=lambda: {"total_count": 1})
            with patch("episode_identity.requests.get", return_value=response) as get:
                with self.assertRaisesRegex(RuntimeError, "receipt or attempt"):
                    episode_identity.check_receipts(path, "owner/repo", "token")
            self.assertEqual(get.call_args.kwargs["params"]["name"], f"youtube-publication-{identity}")

    def test_ambiguous_prior_attempt_blocks_new_upload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            identity = episode_identity.initialize(path, "")
            responses = [SimpleNamespace(raise_for_status=Mock(), json=lambda count=count: {"total_count": count})
                         for count in (0, 1)]
            with patch("episode_identity.requests.get", side_effect=responses) as get:
                with self.assertRaisesRegex(RuntimeError, "attempt"):
                    episode_identity.check_receipts(path, "owner/repo", "token")
            self.assertEqual(get.call_args.kwargs["params"]["name"], f"youtube-attempt-{identity}")

    def test_legacy_recovery_is_preserved_but_cannot_be_published(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.assertEqual(episode_identity.initialize(path, "123"), "legacy-123")
            self.assertEqual(episode_identity.initialize(path, "456"), "legacy-123")
            with patch("episode_identity.requests.get") as get, self.assertRaisesRegex(ValueError, "legacy"):
                episode_identity.check_receipts(path, "owner/repo", "token")
            get.assert_not_called()

    def test_receipt_lookup_failure_does_not_allow_upload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            episode_identity.initialize(path, "")
            response = SimpleNamespace(raise_for_status=Mock(side_effect=RuntimeError("unavailable")))
            with patch("episode_identity.requests.get", return_value=response):
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    episode_identity.check_receipts(path, "owner/repo", "token")


if __name__ == "__main__":
    unittest.main()
