import torch.nn as nn
from torch.nn.init import trunc_normal_
import torch.nn.functional as F
import einops
import timm
import sys

sys.path.append("..")
from config import opt

def _initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            m.weight.data = nn.init.kaiming_normal_(m.weight.data)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.Conv3d) or isinstance(m, nn.ConvTranspose3d):
            m.weight.data = nn.init.kaiming_normal_(m.weight.data)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.BatchNorm2d):
            m.weight.data.fill_(1)
            m.bias.data.zero_()
        elif isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

class TransClassifier(nn.Module):
    def __init__(self, input_dim=64):
        super(TransClassifier, self).__init__()

        self.self_attention = timm.models.vision_transformer.VisionTransformer(
                img_size    =   (opt.seq_l//2, 2),
                patch_size  =   1,
                in_chans    =   input_dim,
                num_classes =   2,
                embed_dim   =   input_dim,
                depth       =   opt.SP_T_Dim,
                num_heads   =   8,
                drop_rate   =   0.1,
            )

        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(input_dim, 2)
        
    def forward(self, x):
        x = einops.rearrange(x, 'B (H W) C -> B C H W', W = 2)
        out_feature = self.self_attention.forward_features(x)
        out_feature = self.self_attention.forward_head(out_feature, pre_logits=True)
        final_output = self.dropout(out_feature)
        final_output = self.classifier(final_output)
        return final_output

class PE_AI(nn.Module):
    def __init__(
        self,
        encoder_stage1,
        num_heads=8,
        lstm_hidden_dims=64,
        output_dim=2,
    ):
        super(PE_AI, self).__init__()

        feature_space_dims = opt.SP_F_dim

        self.encoder_stage1 = encoder_stage1
        encoded_num_features = self.encoder_stage1.num_features
        
        self.encoder_pool = timm.models.vision_transformer.VisionTransformer(
            img_size    =   opt.in_s//32, 
            patch_size  =   1,
            in_chans    =   encoded_num_features,
            num_classes =   2,
            embed_dim   =   encoded_num_features,
            depth       =   opt.SP_C_depth, 
            num_heads   =   12, 
        )

        self.encoder_dense = nn.Sequential(nn.GELU(), nn.Dropout(0.3),
                nn.Linear(encoded_num_features, feature_space_dims),)

        self.classifier = TransClassifier(input_dim=feature_space_dims,)

        self.aux_classifier = nn.Sequential(nn.GELU(), nn.Dropout(0.3), 
            nn.Linear(feature_space_dims, output_dim, bias=False))
        
        # Initialize weights
        _initialize_weights(self.encoder_dense)
        _initialize_weights(self.aux_classifier)

    def forward(self, x):
        batch_size, depth, c, h, w = x.shape
        x = x.view(-1, c, h, w)
        x = self.encoder_stage1.forward_feature(x)
        x = self.encoder_pool.forward_features(x)[:, 0]
        x = self.encoder_dense(x)
        aux_x = self.aux_classifier(x)
        x = x.view(batch_size, depth, -1)
        x = self.classifier(x)
                
        return x, aux_x
        
    def forward_slice(self, x):
        x = einops.rearrange(x, 'D C H W -> C D H W')
        x = x.unsqueeze(1)

        B, C, D, H, W = x.shape
        big_size = max(H, W)
        ratio = opt.in_s / big_size
        new_H = int(H * ratio)
        new_W = int(W * ratio)

        x = F.upsample(x, size=(D, new_H, new_W), mode='trilinear', align_corners=True)
        x = x.squeeze()

        x = einops.rearrange(x, 'C D H W -> D C H W')
        x = x[:,:,:opt.in_s,:opt.in_s]

        D, C, H, W = x.shape
        y_pad = max(0, opt.in_s - H)
        x_pad = max(0, opt.in_s - W)
        x = F.pad(x, (0,x_pad,0,y_pad),mode='constant')

        x = x.unsqueeze(0).contiguous()

        batch_size, depth, c, h, w = x.shape
        x = x.view(-1, c, h, w)

        x = self.encoder_stage1.forward_feature(x)
        x = self.encoder_pool.forward_features(x)[:, 0]
        x = self.encoder_dense(x)
        slice_logits = self.aux_classifier(x)

        case_features = x.view(batch_size, depth, -1)
        case_logits = self.classifier(case_features)
        
        return case_logits, slice_logits
