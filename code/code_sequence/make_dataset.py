import numpy as np
import os
from utils import in_model
from config import opt
import warnings
warnings.filterwarnings("ignore")

class train_Dataset:
    def __init__(self, img_list, info_dict, slice_dict):
        self.img_path = opt.path_img
        self.img_list = img_list
        self.info_dict = info_dict
        self.pid_slice_dict = slice_dict
        return

    def __getitem__(self, idx):
        path_name = self.img_list[idx]
        case_info = self.info_dict[path_name]
        case_cls = case_info['PE']

        if case_cls == 0:
            seq_cls = 0
            seq_slice_cls = [0] * opt.seq_l
            case_slice_list = sorted(self.pid_slice_dict[path_name]['0'])

            if len(case_slice_list) > opt.seq_l:
                case_slice_idx_list = range(0, len(case_slice_list) - opt.seq_l)
                slice_s = np.random.choice(case_slice_idx_list)
                case_slice_list = case_slice_list[slice_s: slice_s+opt.seq_l]
            else:
                gap_z = opt.seq_l - len(case_slice_list)
                case_slice_list = case_slice_list + [case_slice_list[-1]] * gap_z

        else:
            pos_slice_list = self.pid_slice_dict[path_name]['1']
            neg_slice_list = self.pid_slice_dict[path_name]['0']

            case_slice_list = sorted(pos_slice_list + neg_slice_list)

            if len(case_slice_list) > opt.seq_l:
                case_slice_idx_list = range(0, len(case_slice_list) - opt.seq_l)
                seq_cls, count = 0, 0

                while seq_cls == 0:
                    if count == 10:
                        break
                    slice_s = np.random.choice(case_slice_idx_list)
                    tmp_list = case_slice_list[slice_s: slice_s+opt.seq_l]
                    seq_slice_cls = [int(each in pos_slice_list) for each in tmp_list]
                    if sum(seq_slice_cls) >= opt.pos_slice:
                        seq_cls = 1
                    count += 1
            else:
                seq_cls = 1
                gap_z = opt.seq_l - len(case_slice_list)
                tmp_list = case_slice_list + [case_slice_list[-1]] * gap_z

            case_slice_list = tmp_list
            seq_slice_cls = [int(each in pos_slice_list) for each in tmp_list]

        case_slice_path_list = [os.path.join(self.img_path, path_name, each) for each in case_slice_list]
        img = in_model.get_list_img(case_slice_path_list)
        img = in_model.get_three_slices(img)

        seq_slice_cls = np.array(seq_slice_cls)

        return img, seq_cls, seq_slice_cls

    def __len__(self):
        return len(self.img_list)

class val_Dataset:
    def __init__(self, img_list, info_dict, slice_dict):
        self.img_path = opt.path_img
        self.img_list = img_list
        self.info_dict = info_dict
        self.pid_slice_dict = slice_dict
        return

    def __getitem__(self, idx):
        path_name = self.img_list[idx]
        case_info = self.info_dict[path_name]
        case_cls = int(case_info['PE'])

        case_slice_list = sorted(os.listdir(self.img_path + path_name))
        if len(case_slice_list) < opt.seq_l:
            gap_z = opt.seq_l - len(case_slice_list)
            case_slice_list = case_slice_list + [case_slice_list[-1]] * gap_z
        
        case_slice_path_list = [os.path.join(self.img_path, path_name, each) for each in case_slice_list]
        img = in_model.get_val_list_img(case_slice_path_list)

        z = len(case_slice_path_list)
        z_stride = opt.seq_l - opt.z_overlap
        z_list = np.array(list(range(0, z - opt.seq_l, z_stride))  + [z - opt.seq_l])

        pos_slice_list = self.pid_slice_dict[path_name]['1']
        slice_cls_list = [int(each in pos_slice_list) for each in case_slice_list]
        slice_cls_list = np.array(slice_cls_list)
        img = in_model.get_three_slices(img)

        return_list = [path_name, img, case_cls, z_list, slice_cls_list, case_slice_list]
        return return_list

    def __len__(self):
        return len(self.img_list)

class val_Dataset_US:
    def __init__(self, img_list, info_dict):
        self.img_path = opt.path_img
        self.img_list = img_list
        self.info_dict = info_dict

        return

    def __getitem__(self, idx):
        path_name = self.img_list[idx]
        case_path, case_cls = self.info_dict[path_name]

        case_slice_list = sorted(os.listdir(case_path))
        case_slice_path_list = [case_path + each for each in case_slice_list]
        img = in_model.get_val_list_img(case_slice_path_list)

        z_list = in_model.get_val_list(img)
        z_list = np.array(z_list)

        img = in_model.get_three_slices(img)

        return_list = [path_name, img, case_cls, z_list]
        return return_list

    def __len__(self):
        return len(self.img_list)