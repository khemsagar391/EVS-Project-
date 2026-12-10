import glob
import cv2
import numpy as np

values = set()
for path in glob.glob("data/raw/masks/*.tif"):
    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    values.update(np.unique(mask).tolist())
print("Label values found:", sorted(values))