"""Project-wide constants for CropGuard."""

DATASET_HANDLE = "abdallahalidev/plantvillage-dataset"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
RANDOM_SEED = 42

TARGET_CROPS = ("Tomato", "Potato")
CLASS_SEPARATOR = "___"
EXPECTED_CLASS_COUNT = 13

SPLIT_NAMES = ("train", "val", "test")
VAL_RATIO = 0.15
TEST_RATIO = 0.15
MIN_IMAGES_PER_CLASS = 10
HASH_CHUNK_SIZE = 1024 * 1024

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 4
