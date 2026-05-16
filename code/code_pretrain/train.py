import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
import random
import torch
from torch.autograd import Variable
import torch.utils.data as Data
from functools import partial
from typing import List
from config import opt
from utils import non_model, in_model
from make_dataset import train_Dataset
from net import model_2d_timm, decoder
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

import resource
rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (4000, rlimit[1]))

def train(**kwargs):
    kwargs = non_model.read_kwargs(kwargs)    
    opt.load_config('./param.txt')
    config_dict = opt._spec(kwargs)

    save_model_folder = '../model/%s_%s/' % (opt.path_key, opt.target) + str(opt.net_idx) + '/'
    save_Encoder_folder = '../model/PT_Encoder/' + str(opt.net_idx) + '/'

    os.makedirs(save_model_folder, exist_ok=True)
    os.makedirs(save_Encoder_folder, exist_ok=True)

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
    enc = model_2d_timm.build_sparse_encoder(
        name=opt.model, 
        input_size=opt.in_s,
        in_chans=3
        )

    dec = decoder.LightDecoder(
        up_sample_ratio = enc.downsample_raito, 
        output_c = opt.dim,
        sbn=False)
    
    model_spark = model_2d_timm.SparK(
        sparse_encoder=enc, 
        dense_decoder=dec, 
        mask_ratio=opt.mask,
        densify_norm=opt.densify_norm
        )

    model_spark.cuda()
    print('=========== Model Load Done ===========')

    param_groups: List[dict] = in_model.get_param_groups(model_spark, nowd_keys={'cls_token', 'pos_embed', 'mask_token', 'gamma'})
    opt_clz = partial(torch.optim.AdamW, betas=(0.9, 0.999))
    optimizer = opt_clz(params=param_groups, lr=opt.lr, weight_decay=1e-5)
    print('================== AdamW lr = %.8f ==================' % opt.lr)
    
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
    with open('../config/RSPECT_dict.json', 'r') as f:
        RSPECT_dict = json.load(f)

    # train set
    train_pid_list = sorted(RSPECT_dict['Train']) * 50
    train_set = train_Dataset(train_pid_list)
    train_data_num = len(train_set.img_list)
    train_batch = Data.DataLoader(dataset=train_set, batch_size=opt.train_bs, shuffle=True, num_workers=opt.num_workers, 
                                  worker_init_fn=worker_init_fn, drop_last=True)
    iters_train = (len(train_batch))
    log_gap = max(8, iters_train // 500)
    print('load train data done, num =', train_data_num)
    print('load train iter, num =', iters_train)
    print('load log gap, num =', log_gap)

    ###### Task based metric ######
    min_loss = 1
    
    ###### Start Training ######
    for e in range(opt.ep):
        tmp_epoch = e + opt.start_epoch

        tmp_lr = optimizer.__getstate__()['param_groups'][0]['lr']
        print('============== Epoch %s lr=%.8f | %s ================' % (tmp_epoch, tmp_lr, opt.net_idx))
        
        model_spark.train()
        optimizer.zero_grad()
        early_clipping = opt.clip > 0 and not hasattr(optimizer, 'global_grad_norm')

        if early_clipping:
            params_req_grad = [p for p in model_spark.parameters() if p.requires_grad]

        train_loss = []
        
        for i, x in tqdm(enumerate(train_batch)):
            in_model.lr_wd_annealing(
                optimizer, opt.lr, opt.wd, opt.wde, i + e * iters_train, opt.wp_ep * iters_train, opt.ep * iters_train)

            im = Variable(x.type(torch.FloatTensor).cuda()).squeeze()
            loss = model_spark(im, active_b1ff=None, vis=False)
            optimizer.zero_grad()

            loss.backward()
            loss = loss.item()
            train_loss.append(loss)

            if early_clipping: 
                torch.nn.utils.clip_grad_norm_(params_req_grad, opt.clip).item()
            optimizer.step()
            torch.cuda.synchronize()

            if i % log_gap == 0:
                print('Epoch %s Iter %s | Loss %.4f'%(e, i, loss))

        train_loss = np.mean(train_loss)
        print('Epoch %s, train_loss: %.4f'%(tmp_epoch, train_loss))

        if train_loss < min_loss:
            min_loss = min(train_loss, min_loss)
            save_dict = {}
            save_dict['net'] = model_spark
            save_dict['config_dict'] = config_dict
            torch.save(save_dict, save_model_folder + '%s_Loss_%.4f.pkl' % (str(tmp_epoch).rjust(4, '0'), train_loss))

            save_dict = {}
            save_dict['net'] = model_spark.sparse_encoder.sp_cnn
            torch.save(save_dict, save_Encoder_folder + '%s_Loss_%.4f.pkl' % (str(tmp_epoch).rjust(4, '0'), train_loss))

            del save_dict
            print('====================== model save ========================')

        torch.cuda.empty_cache()

if __name__ == '__main__':
    import fire

    fire.Fire()
    
