import random
from utils import in_model
from config import opt
import json
import warnings
warnings.filterwarnings("ignore")

class train_Dataset:
    def __init__(self, img_list):
        self.img_path = opt.path_img
        self.img_list = img_list

        with open('../config/RSPECT_pid_slices.json', 'r') as f:
            self.pid_file_dict = json.load(f)
        return

    def __getitem__(self, idx):
        pid = self.img_list[idx]
        path_dict = self.pid_file_dict[pid]
        path_list = sorted([v for k, v in path_dict.items()])

        path_name = random.choice(path_list, )

        case_choose_list = in_model.get_choose_slices(path_name, self.pid_file_dict[pid])
        case_choose_list = [self.img_path + pid + '/' + each for each in case_choose_list]
        img = in_model.get_list_img(case_choose_list).astype('float32')
                
        return img

    def __len__(self):
        return len(self.img_list)
