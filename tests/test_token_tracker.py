import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from ai_scientist.utils.token_tracker import TokenTracker
from launch_scientist_bfts import save_token_tracker


class TokenTrackerSerializationTest(unittest.TestCase):
    def test_datetime_timestamp_is_serialized_as_iso_8601(self):
        tracker = TokenTracker()
        timestamp = datetime(2026, 8, 12, 13, 8, 29, tzinfo=timezone.utc)

        tracker.add_interaction(
            "test-model",
            "system",
            "prompt",
            "response",
            timestamp,
        )

        interactions = tracker.get_interactions()
        json.dumps(interactions)
        self.assertEqual(
            interactions["test-model"][0]["timestamp"],
            "2026-08-12T13:08:29+00:00",
        )

    def test_legacy_datetime_values_are_serializable_on_export(self):
        tracker = TokenTracker()
        tracker.interactions["legacy-model"].append(
            {
                "system_message": "system",
                "prompt": "prompt",
                "response": "response",
                "timestamp": datetime(2026, 8, 12, 13, 8, 29),
            }
        )

        interactions = tracker.get_interactions()
        encoded = json.dumps(interactions)

        self.assertIn('"timestamp": "2026-08-12T13:08:29"', encoded)

    @mock.patch("launch_scientist_bfts.token_tracker")
    def test_failed_export_preserves_previous_interaction_archive(self, tracker):
        tracker.get_summary.return_value = {}
        tracker.get_interactions.return_value = {"bad": object()}

        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "token_tracker_interactions.json"
            archive.write_text('{"previous": true}', encoding="utf-8")

            with self.assertRaises(TypeError):
                save_token_tracker(tmp)

            self.assertEqual(archive.read_text(encoding="utf-8"), '{"previous": true}')
            self.assertFalse(Path(f"{archive}.tmp").exists())


if __name__ == "__main__":
    unittest.main()
