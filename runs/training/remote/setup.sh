#!/bin/bash
# The GPU box's one-time setup (run as ubuntu on the Deep Learning AMI, which ships CUDA PyTorch in /opt/pytorch):
# a venv over that PyTorch with rfdetr's training extras, the data folder. Weights & Biases key goes to ~/.netrc
# separately (scp'd from the Mac).
set -e
sudo mkdir -p /data && sudo chown ubuntu /data
cd ~
/opt/pytorch/bin/python -m venv --system-site-packages ~/venv
. ~/venv/bin/activate
pip install -q --upgrade pip
pip install -q "rfdetr[train]" huggingface_hub pillow wandb
python -c "import torch, rfdetr; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
echo setup-done
