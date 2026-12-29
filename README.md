# DW-PCC: Diffusion model-based wavelet-domain components refining for underwater image enhancement via physics-inspired color correction

Implementation of [DW-PCC](https://doi.org/10.1016/j.dsp.2026.106695), published in *Digital Signal Processing*.

Jianming Zhang, Yiting Yang, Xiangnan Shi, Tongxi Li, and Lei Wang

## Environment Installation

The code was tested with Python 3.8.19, PyTorch 1.13.1, torchvision 0.14.1 and CUDA 11.7.

```bash
conda create -n dwpcc python=3.8.19 -y
conda activate dwpcc
python -m pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install numpy==1.24.4 Pillow==9.5.0 PyYAML==6.0.2 pytorch-msssim==1.0.0 thop ptflops==0.7.3
```

Use the commands above for this environment. The original `requirements.txt` includes older package versions and omits some of the imports used here.

## Project Paths Setup

Run the scripts from the repository root on Linux. Configure the paired image loader in [configs/config.yml](configs/config.yml). Set the dataset root and choose a separate checkpoint directory for each experiment to avoid overwriting previous runs.

```yaml
data:
    type: "dataset"
    data_dir: "/path/to/dataset"
    ckpt_dir: "ckpt/"
```

The `train_dataset` and `test_dataset` fields name the split folders under `data_dir`.

## Data Preparation

Organize paired input and reference images into training and test folders before running either script.

```text
<dataset root>/
├── train/
│   ├── raw/
│   └── ref/
└── test/
    ├── raw/
    └── ref/
```

Both scripts initialize both data loaders. Put each raw image and its reference in the corresponding folders. The loader uses the same filename for the reference unless it contains `raw`, which is replaced with `ref`.

The split lists are not distributed. On Linux, if `train/train_raw.txt` or `test/test_raw.txt` is missing, the loader creates it from the images in the corresponding `raw/` folder. This step only lists existing files. You choose which pairs belong to each split.

## Training

```bash
python train.py --config config.yml --sampling_timesteps 10 --image_folder results/
```

The configuration template uses 128 × 128 crops, a batch size of 8 and 500 epochs. The paper reports a batch size of 16 and 250 epochs.

Every 5,000 updates, the script saves validation images under `<image_folder>/step_<step>/` and then writes `model_epoch<N>.pth.tar` to `data.ckpt_dir`. Training with `--resume` loads the model and EMA weights and starts the optimizer, scheduler and step counter from scratch.

## Inference

**You must supply your own trained checkpoint.** Train the model first or provide a compatible checkpoint containing `state_dict` and `ema_helper`. The `--resume` argument is required for inference. Replace the example path below with your checkpoint file. A nonexistent file raises `FileNotFoundError`.

```bash
python evaluate.py --config config.yml --resume /path/to/checkpoint.pth.tar --sampling_timesteps 10 --image_folder results/
```

Inference uses the model weights with `ema=False`. Use a CUDA device for checkpoints saved on CUDA. Validation and inference pad each image to multiples of 32 and remove the padding before saving. For example, the enhanced image for `image.png` is saved at `<image_folder>/test/image.png/image.png_pred_x.png`.

## Citation

```bibtex
@article{zhang2027dwpcc,
  title   = {{DW-PCC}: Diffusion model-based wavelet-domain components refining for underwater image enhancement via physics-inspired color correction},
  author  = {Zhang, Jianming and Yang, Yiting and Shi, Xiangnan and Li, Tongxi and Wang, Lei},
  journal = {Digital Signal Processing},
  volume  = {187},
  pages   = {106695},
  year    = {2027},
  doi     = {10.1016/j.dsp.2026.106695}
}
```

## Acknowledgments

This project builds on [Diffusion-Low-Light](https://github.com/JianghaiSCU/Diffusion-Low-Light). We thank the authors for sharing their code. The U-Net implementation also credits [DDIM](https://github.com/ermongroup/ddim) and [DDRM](https://github.com/bahjat-kawar/ddrm).
