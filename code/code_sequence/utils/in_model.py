import numpy as np
import SimpleITK as sitk
from copy import deepcopy
from config import opt
import process

################################## for data ##################################
def get_three_slices(img_array):
    img_array_f = deepcopy(img_array[:-1])
    img_array_f = np.concatenate([img_array[0][np.newaxis], img_array_f], axis=0)[np.newaxis]

    img_array_b = deepcopy(img_array[1:])
    img_array_b = np.concatenate([img_array_b, img_array[-1][np.newaxis]], axis=0)[np.newaxis] 

    tmp_img_list = [img_array_f, img_array[np.newaxis], img_array_b]

    tmp_img = np.concatenate(tmp_img_list, axis=0)
    tmp_img = tmp_img.transpose(1,0,2,3)

    return tmp_img

def get_list_img(img_path_list):
    img_list = []
    for img_path in img_path_list:
        tmp_img = sitk.GetArrayFromImage(sitk.ReadImage(img_path)).astype('float32')[np.newaxis]
        img_list.append(tmp_img)

    tmp_img = np.concatenate(img_list, axis=0)
    tmp_img = add_win(tmp_img)

    tmp_img = process.train_preprocess(tmp_img)[0]
    return tmp_img

def get_val_list(tmp_img):    
    z, y, x = tmp_img.shape
    z_stride = opt.seq_l - opt.z_overlap
    z_list = np.array(list(range(0, z - opt.seq_l, z_stride))  + [z - opt.seq_l])
    
    return z_list

def get_val_list_img(img_path_list):
    img_list = []
    for img_path in img_path_list:
        tmp_img = sitk.GetArrayFromImage(sitk.ReadImage(img_path)).astype('float32')[np.newaxis]
        img_list.append(tmp_img)

    tmp_img = np.concatenate(img_list, axis=0)
    tmp_img = add_win(tmp_img)
    return tmp_img

################################## for process ##################################
# white: (x - x.mean) / x.std
# win: (x[win_min:win_max] - win_min) / (win_max - win_min)
# un: (x - win_min) / (win_max - win_min)
def add_win(img):
    if opt.win == 'white':
        img_mean = np.mean(img)
        img_std = np.std(img)
        img = (img - img_mean) / img_std
    elif opt.win == 'win':
        left_win = opt.win_v[0]
        right_win = opt.win_v[1]
        img = img.clip(left_win, right_win)
        img = (img - left_win) / (right_win - left_win)
    elif opt.win == 'un':
        left_win = img.min()
        right_win = img.max()
        img = (img - left_win) / (right_win - left_win)
    elif opt.win == 'ci':
        left_win = np.percentile(img, 2.5)
        right_win = np.percentile(img, 97.5)
        img = img.clip(left_win, right_win)
        img = (img - left_win) / (right_win - left_win)
    elif opt.win == 'ciw':
        left_win = np.percentile(img, 2.5)
        right_win = np.percentile(img, 97.5)
        img = img.clip(left_win, right_win)

        img_mean = np.mean(img)
        img_std = np.std(img)
        img = (img - img_mean) / img_std
    return img