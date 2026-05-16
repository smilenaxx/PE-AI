import numpy as np
from config import opt
from PIL import ImageFile
from batchgenerators.transforms.abstract_transforms import Compose
from batchgenerators.transforms.spatial_transforms import *
from batchgenerators.transforms.crop_and_pad_transforms import *

ImageFile.LOAD_TRUNCATED_IMAGES = True

def train_preprocess(img_cube):
    ######### pre norm #########
    if len(img_cube.shape) == 2:
        trans_dict = {'data': img_cube[np.newaxis, np.newaxis]}
    elif len(img_cube.shape) == 3:
        trans_dict = {'data': img_cube[np.newaxis]}

    ######### Crop & Pad #########
    CP_transforms = []
    CP_transforms.append(
        RandomCropTransform(crop_size=(opt.in_s, opt.in_s))
    )
    CP_transforms = Compose(CP_transforms)
    trans_dict = CP_transforms(**trans_dict)

    img_cube = trans_dict['data']
    return img_cube
