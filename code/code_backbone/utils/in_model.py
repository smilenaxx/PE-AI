import numpy as np
import SimpleITK as sitk
from config import opt
import process
from builtins import range

################################## for data ##################################
def get_list_img(img_path_list):
    img_list = []
    for img_path in img_path_list:
        tmp_img = sitk.GetArrayFromImage(sitk.ReadImage(img_path)).astype('float32')[np.newaxis]
        img_list.append(tmp_img)

    tmp_img = np.concatenate(img_list, axis=0)
    tmp_img = add_win(tmp_img)
    tmp_img = process.train_preprocess(tmp_img)[0]
    return tmp_img

def get_val_img(img_path):
    tmp_img = sitk.GetArrayFromImage(sitk.ReadImage(img_path)).astype('float32')
    tmp_img = add_win(tmp_img)
    
    tmp_img = process.val_preprocess(tmp_img)
    tmp_img = tmp_img[:, np.newaxis]
    return tmp_img

################################## for process ##################################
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

################################## for dataset ##################################
class Balance_Batch_Sampler:
    def __init__(self, sampler, custom_set, batch_size: int) -> None:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or \
                batch_size <= 0:
            raise ValueError("batch_size should be a positive integer value, "
                             "but got batch_size={}".format(batch_size))

        self.sampler = sampler
        self.custom_set = custom_set
        self.batch_size = batch_size
        
    def __iter__(self):
        batch = [0] * self.batch_size
        idx_in_batch = 0
        for idx in self.sampler:
            case_name = self.custom_set.img_list[idx]
            case_cls = self.custom_set.info_dict[case_name]['PE']
            if np.random.random() < 0.8 and case_cls == 0:
                continue
            
            batch[idx_in_batch] = idx
            idx_in_batch += 1
            if idx_in_batch == self.batch_size:
                yield batch
                idx_in_batch = 0
                batch = [0] * self.batch_size
        
        if idx_in_batch > 0:
            yield batch[:idx_in_batch]

    def __len__(self) -> int:
        return (len(self.sampler) + self.batch_size - 1) // self.batch_size

def get_choose_slices(case_slice_list, pid_slice_dict):
    while True:
        case_choose = np.random.choice(case_slice_list)
        case_pid, case_idx, case_label = case_choose.split('_')
        case_idx = int(case_idx)

        case_choose_list = []
        case_return_flag = True

        case_s = case_idx - opt.dim // 2
        case_e = case_s + opt.dim

        for tmp_idx in range(case_s, case_e):
            tmp_idx = str(tmp_idx)
            if tmp_idx not in pid_slice_dict:
                case_return_flag = False
                break

            case_file = pid_slice_dict[tmp_idx]
            case_choose_list.append(case_file)
        
        if case_return_flag: return case_choose_list