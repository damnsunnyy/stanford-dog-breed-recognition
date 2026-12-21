"""Validate saved model metadata before loading weights or mapping class outputs."""

EXPECTED_CLASSES = 120
EXPECTED_ARCHITECTURE = "efficientnet_b0"
EXPECTED_IMAGE_SIZE = 224


def validate_checkpoint_metadata(checkpoint, expected_classes=None):
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary.")
    names = checkpoint.get("class_names")
    if not isinstance(names, list) or len(names) != EXPECTED_CLASSES:
        raise ValueError(f"Checkpoint must contain exactly {EXPECTED_CLASSES} class names.")
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("Checkpoint class names must be non-empty strings.")
    if len(set(names)) != len(names):
        raise ValueError("Checkpoint class names must be unique.")
    if expected_classes is not None and names != list(expected_classes):
        raise ValueError("Checkpoint class order does not match the dataset class order.")
    if checkpoint.get("architecture") != EXPECTED_ARCHITECTURE:
        raise ValueError(f"Expected architecture metadata {EXPECTED_ARCHITECTURE!r}.")
    if checkpoint.get("image_size") != EXPECTED_IMAGE_SIZE:
        raise ValueError(f"Expected image_size metadata {EXPECTED_IMAGE_SIZE}.")
    if not isinstance(checkpoint.get("model_state_dict"), dict):
        raise ValueError("Checkpoint is missing model_state_dict.")
    return names
