"""GreenCover: multi-class land cover and green-cover estimation from aerial & satellite RGB imagery."""

TILE_SIZE = 512
WOODLAND_CLASS = 2  # LandCover.ai label for woodland (trees)
NUM_CLASSES = 5

# Raw LandCover.ai class IDs:
#   0: Open Land / Grass / Fields (Background)
#   1: Building
#   2: Trees / Woodland
#   3: Water Bodies
#   4: Road
CLASS_NAMES = (
    "Open Land / Grass",
    "Building",
    "Trees / Woodland",
    "Water Bodies",
    "Road",
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
