import numpy as np
import cv2
from config import opt
from PIL import ImageFile
from batchgenerators.transforms.abstract_transforms import Compose
from batchgenerators.transforms.spatial_transforms import *
from batchgenerators.transforms.crop_and_pad_transforms import *

ImageFile.LOAD_TRUNCATED_IMAGES = True

def train_preprocess(img_cube):
    if len(img_cube.shape) == 2:
        trans_dict = {'data': img_cube[np.newaxis, np.newaxis]}
    elif len(img_cube.shape) == 3:
        trans_dict = {'data': img_cube[np.newaxis]}

    ######### augmentation #########
    if np.random.uniform(0, 1) < 0.3:
        tr_transforms = []
        scale = np.random.uniform(0.9, 1.1)
        tr_transforms.append(
            ZoomTransform(scale)
        )
        tr_transforms = Compose(tr_transforms)
        trans_dict = tr_transforms(**trans_dict)

    ######### Crop & Pad #########
    CP_transforms = []
    CP_transforms.append(
        RandomCropTransform(crop_size=(opt.in_s, opt.in_s))
    )
    CP_transforms = Compose(CP_transforms)
    trans_dict = CP_transforms(**trans_dict)

    img_cube = trans_dict['data']
    return img_cube

def val_preprocess(img_cube):
    y, x = img_cube.shape
    scale = opt.in_s / max(y, x)
    new_y = int(round(y * scale))
    new_x = int(round(x * scale))

    img_cube = cv2.resize(img_cube, (new_x, new_y), interpolation=cv2.INTER_LINEAR)
    pad_y = opt.in_s - new_y
    pad_x = opt.in_s - new_x
    img_cube = np.pad(img_cube, ((0, pad_y), (0, pad_x)), mode='constant', constant_values=0)
    img_cube = img_cube[np.newaxis]

    return img_cube
