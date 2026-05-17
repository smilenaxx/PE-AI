import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
import random
import torch
from torch import nn
import torch.nn.functional as F
import torch.utils.data as Data

from config import opt
from utils import non_model
from make_dataset import train_Dataset, val_Dataset
from net import convnext
from net import model_SP

import numpy as np
from sklearn.metrics import roc_auc_score

from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

import resource
rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (4000, rlimit[1]))

def train(**kwargs):
    kwargs, data_info_dict = non_model.read_kwargs(kwargs)    
    opt.load_config('./param.txt')
    config_dict = opt._spec(kwargs)
    
    save_model_folder = '../model/%s_%s/' % (opt.path_key, opt.target) + str(opt.net_idx) + '/'
    save_info_folder = '../info/%s_%s/' % (opt.path_key, opt.target) + str(opt.net_idx) + '/'
    os.makedirs(save_model_folder, exist_ok=True)
    os.makedirs(save_info_folder, exist_ok=True)
    with open(save_info_folder + 'config.json', 'w', encoding='utf-8') as json_file:
        json.dump(config_dict, json_file, ensure_ascii=False, indent=4)

    GLOBAL_SEED = 2025
    random.seed(GLOBAL_SEED)
    np.random.seed(GLOBAL_SEED)
    torch.manual_seed(GLOBAL_SEED)
    torch.cuda.manual_seed(GLOBAL_SEED)
    torch.cuda.manual_seed_all(GLOBAL_SEED)
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    data_gpu = opt.gpu_idx
    torch.cuda.set_device(data_gpu)

    print('=========== Model Loading ===========')
    encoder_net = convnext.convnext_tiny_spark(num_classes=2, drop_path_rate=0.1, sparse=False)

    load_model_folder = '../PT_Encoder/CNT_%s/'%opt.model
    save_model_list = sorted(os.listdir(load_model_folder))
    save_model_list = [each for each in save_model_list if each.endswith('pkl')]
    use_model = sorted(save_model_list)[-1]
    print(opt.model, use_model)

    load_model_path = load_model_folder + use_model
    try:
        pt_model = torch.load(load_model_path, map_location=torch.device('cpu'), weights_only=False)['net'].state_dict()
    except:
        pt_model = torch.load(load_model_path, map_location=torch.device('cpu'))['net'].state_dict()

    encoder_net.load_state_dict(pt_model, strict=False)
    net = model_SP.PE_AI(encoder_net)
    net.cuda()
    print('=========== Model Load Done ===========')

    # Optim
    lr, lr_end = opt.lr, opt.lr * opt.lr_reduce
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, net.parameters()), lr=lr, weight_decay=opt.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 30, lr_end, -1, verbose=False)
    print('================== AdamW lr = %.8f, lr end = %.8f ==================' % (lr, lr_end))

    # Loss
    train_criterion = nn.CrossEntropyLoss()

    ###### Dataloader Setting ######
    def set_seed(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    GLOBAL_WORKER_ID = None

    def worker_init_fn(worker_id):
        global GLOBAL_WORKER_ID
        GLOBAL_WORKER_ID = worker_id
        set_seed(GLOBAL_SEED + worker_id)

    # data info
    info_dict_path = '../config/RSPECT_info.json'
    with open(info_dict_path, 'r') as f:
        info_dict = json.load(f)

    # slice info
    slice_dict_path = '../config/RSPECT_slice_info.json'
    with open(slice_dict_path, 'r') as f:
        slice_dict = json.load(f)

    # train set
    train_pid_list = data_info_dict['Train']
    train_pos_list = [each for each in train_pid_list if info_dict[each]['PE']==1]
    train_neg_list = [each for each in train_pid_list if info_dict[each]['PE']==0]
    train_pid_list = sorted(train_pos_list * opt.train_pos_r + train_neg_list)
    train_set = train_Dataset(train_pid_list, info_dict, slice_dict)
    train_data_num = len(train_set.img_list)
    train_batch = Data.DataLoader(dataset=train_set, batch_size=opt.train_bs, shuffle=True, 
                                  num_workers=opt.num_workers, worker_init_fn=worker_init_fn)
    print('load train data done, num =', train_data_num)

    # val set
    val_pid_list = sorted(data_info_dict['Val'])
    val_set = val_Dataset(val_pid_list, info_dict, slice_dict)
    val_data_num = len(val_set.img_list)
    val_batch = Data.DataLoader(dataset=val_set, batch_size=opt.val_bs, shuffle=False,
                                num_workers=opt.test_num_workers, worker_init_fn=worker_init_fn)
    print('load val data done, num =', val_data_num)

    ###### Task based metric ######
    best_metric = 0
    epoch_save = 0
    
    ###### Start Training ######
    for e in range(opt.epoch):
        tmp_epoch = e + opt.start_epoch
        tmp_lr = optimizer.__getstate__()['param_groups'][0]['lr']
        print('============== Epoch %s lr=%.8f | %s ================' % (tmp_epoch, tmp_lr, opt.net_idx))

        if tmp_epoch > epoch_save + opt.gap_epoch:
            return
        
        net.train()
        train_loss = []
        train_loss_case = []
        train_loss_slice = []

        for return_list in tqdm(train_batch):
            optimizer.zero_grad()
            x, y, y_slice = return_list

            im = x.type(torch.FloatTensor).cuda().squeeze()
            y = y.long().cuda().squeeze()
            y_slice = y_slice.reshape(-1).long().cuda().squeeze()

            if len(im.shape) == 4:
                continue

            y_pre, y_slice_pre = net(im)
            
            loss_case = train_criterion(y_pre, y)
            loss_slice = train_criterion(y_slice_pre, y_slice)
            
            if tmp_epoch >= 10:
                aux_w = 0.5
            else:
                aux_w = 0.8

            loss = loss_case * (1-aux_w) + loss_slice * aux_w

            loss.backward()
            optimizer.step()
            train_loss.append(loss.item())
            train_loss_case.append(loss_case.item())
            train_loss_slice.append(loss_slice.item())
            
            del im

        train_loss = np.mean(train_loss)
        
        print('epoch %s, train_loss: %.4f'%(tmp_epoch, train_loss))
        print('epoch %s, case loss: %.4f'%(tmp_epoch, np.mean(train_loss_case)))
        print('epoch %s, slice loss: %.4f'%(tmp_epoch, np.mean(train_loss_slice)))

        torch.cuda.empty_cache()

        net = net.eval()

        pre_list = []
        label_list = []
    
        with torch.no_grad():
            for return_list in tqdm(val_batch):
                case_name, x, y, z_list, _, _ = return_list
                case_name = case_name[0]

                x = x[0].type(torch.FloatTensor).cuda()
                if z_list.shape[1] == 1:
                    z_list = [z_list.squeeze().data]
                else:
                    z_list = list(z_list.squeeze().data.numpy())

                pre_pid_list = []

                for pos_z in z_list:
                    tmp_x = x[pos_z: pos_z + opt.seq_l]
                    y_pre, _ = net.forward_slice(tmp_x)
                    y_pre_v = float(F.softmax(y_pre, dim=1).data.cpu().squeeze().numpy()[1])
                    pre_pid_list.append(y_pre_v)

                final_pid_pre = np.max(pre_pid_list)
                pre_list.append(final_pid_pre)

                label_save = int(y.data)
                label_list.append(label_save)

                # 清除缓存，减少训练中内存占用
                del x, y_pre
                torch.cuda.empty_cache()

        label_array = np.array(label_list)
        pre_array = np.array(pre_list)

        auc = roc_auc_score(label_array, pre_array)
        print('AUC: %.4f'%auc)

        if auc > best_metric:
            best_metric = max(auc, best_metric)
            epoch_save = tmp_epoch
            save_dict = {}
            save_dict['net'] = net
            save_dict['config_dict'] = config_dict
            torch.save(save_dict, save_model_folder + '%s_Loss_%.4f_AUC_%.4f.pkl' %
                    (str(tmp_epoch).rjust(3, '0'), train_loss, auc))

            del save_dict
            print('====================== model save ========================')

        scheduler.step()

        torch.cuda.empty_cache()

if __name__ == '__main__':
    import fire

    fire.Fire()
    
