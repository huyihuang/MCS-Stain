# [TMI 2025] MCS-Stain: Boosting FFPE-to-HE Virtual Staining with Multiple Cell Semantics
*Yihuang Hu, Zhicheng Du, Weiping Lin, Shurong Yang, Lequan Yu, Guojun Zhang, Liansheng Wang†*
<div align=left><img width="95%" src="./fig1.png"/></div>

## Installation
- Clone this repo:
```shell
git clone https://github.com/huyihuang/MCS-Stain && cd MCS-Stain
```

## Data Preprocess
- We first construct the dataset in `[DATASET DIR]` as the following format:
```bash
[DATASET DIR]
     ├────── trainA
                ├────── train_1.jpg
                ├────── train_2.jpg
                             :
                └────── train_N.jpg
     ├────── trainB
                ├────── train_1.jpg
                ├────── train_2.jpg
                             :
                └────── train_N.jpg
     ├────── testA
                ├────── test_1.jpg
                ├────── test_2.jpg
                            :
                └────── test_N.jpg
     └────── testB
                ├────── test_1.jpg
                ├────── test_2.jpg
                            :
                └────── test_N.jpg
```
## 📦 Download Weights of pretrained cell segmentation Models
- including Weights of cellpose2.0, cellvit, and hovernet:
```bash
🔗 [Baidu Pan](https://pan.baidu.com/s/1NToRC3wR2x43ALNctCDKSg?pwd=vmdg) (提取码: vmdg)
```
- put them under
```bash
./models/
```
## Training
- use cellpose2.0 pretrained model:
```shell
python train.py --dataroot [DATASET DIR] --name [EXPERIMENT NAME] \
--no_instance --no_vgg_loss --use_cp_loss --use_cp_mask --use_idt_feat_loss --gpu_ids 0
```
- use cellvit pretrained model:
```shell
python train.py --dataroot [DATASET DIR] --name [EXPERIMENT NAME] \
--no_instance --no_vgg_loss --use_cvt_loss --use_cvt_mask --use_idt_feat_loss --gpu_ids 0
```
- use hover-net pretrained model:
```shell
python train.py --dataroot [DATASET DIR] --name [EXPERIMENT NAME] \
--no_instance --no_vgg_loss --use_hv_loss --use_hv_mask --use_idt_feat_loss --gpu_ids 0
```

## Inference
```shell
python test.py --dataroot [DATASET DIR] --name [EXPERIMENT NAME] --phase [TEST PHASE] --which_epoch [EPOCH] --all --gpu_ids 0
```

## Note
- Our implementation builds on the following publicly available codes.
  - [Pix2pixHD](https://github.com/NVIDIA/pix2pixHD) - Wang, Ting-Chun, et al. "High-resolution image synthesis and semantic manipulation with conditional gans." Proceedings of the IEEE conference on computer vision and pattern recognition. 2018.

## Citation
Please cite our paper if this work is helpful to your research.

## Contact
If you have any questions, please contact Yihuang Hu (huyihuang@stu.xmu.edu.cn).
