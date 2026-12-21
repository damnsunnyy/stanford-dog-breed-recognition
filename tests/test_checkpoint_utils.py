import unittest

from checkpoint_utils import validate_checkpoint_metadata


def valid_checkpoint():
    return {
        "class_names": [f"breed-{index}" for index in range(120)],
        "architecture": "efficientnet_b0",
        "image_size": 224,
        "model_state_dict": {"weight": object()},
    }


class CheckpointMetadataTests(unittest.TestCase):
    def test_accepts_expected_checkpoint_metadata(self):
        checkpoint = valid_checkpoint()
        self.assertEqual(validate_checkpoint_metadata(checkpoint), checkpoint["class_names"])

    def test_rejects_missing_or_incomplete_metadata(self):
        for checkpoint in (None, {}, {"class_names": []}):
            with self.subTest(checkpoint=checkpoint):
                with self.assertRaises(ValueError):
                    validate_checkpoint_metadata(checkpoint)

    def test_rejects_duplicate_or_empty_class_names(self):
        checkpoint = valid_checkpoint()
        checkpoint["class_names"][1] = checkpoint["class_names"][0]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_checkpoint_metadata(checkpoint)
        checkpoint = valid_checkpoint()
        checkpoint["class_names"][0] = ""
        with self.assertRaisesRegex(ValueError, "non-empty"):
            validate_checkpoint_metadata(checkpoint)

    def test_rejects_class_order_mismatch(self):
        checkpoint = valid_checkpoint()
        expected = list(checkpoint["class_names"])
        expected[0], expected[1] = expected[1], expected[0]
        with self.assertRaisesRegex(ValueError, "class order"):
            validate_checkpoint_metadata(checkpoint, expected_classes=expected)

    def test_rejects_architecture_and_image_size_mismatch(self):
        checkpoint = valid_checkpoint()
        checkpoint["architecture"] = "resnet18"
        with self.assertRaisesRegex(ValueError, "architecture"):
            validate_checkpoint_metadata(checkpoint)
        checkpoint = valid_checkpoint()
        checkpoint["image_size"] = 256
        with self.assertRaisesRegex(ValueError, "image_size"):
            validate_checkpoint_metadata(checkpoint)


if __name__ == "__main__":
    unittest.main()
