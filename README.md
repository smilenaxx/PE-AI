# AI-assisted CTPA interpretation for pulmonary embolism with large-scale multicohort validation and a multi-reader study
Pengxin Yu, et al.

## Stage 1 - Backbone selection
**Run the training and validation commands from the `code_backbone` directory**

### Training Command
```bash
python train.py train --path_key Backbone --target CNP --model convnext_tiny --net_idx CNT_BS128_S384
```
### Validation Command
```bash
python val.py val --path_key Backbone --target CNP --model convnext_tiny --net_idx CNT_BS128_S384
```
### Notes
The default settings are defined in `param.txt`. Command-line arguments override the corresponding values in `param.txt`.
- target: **CNP** means no pretrain; **CP** means pretrain

## Stage 2 - Model Pre-train
**Run the training commands from the `code_pretrain` directory**
### Pre-training Command
```bash
python train.py train --path_key PT --target MAEsc --gpu_idx 0 --net_idx CNT_M60 --model convnext_tiny --mask 0.6
```
### Notes
The default settings are defined in `param.txt`. Command-line arguments override the corresponding values in `param.txt`.
- mask: `0.2` / `0.4` / `0.6` / `0.8` means mask ratio
### Outputs
- Encoder checkpoint: `../model/PT_Encoder/<net_idx>/`
