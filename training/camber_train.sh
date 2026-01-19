#!/bin/bash
# Camber Cloud Training Script for ENVEL YOLO
# Run from WSL: bash /mnt/d/ENVEL/training/camber_train.sh

set -e

# Add camber to path
export PATH="$HOME/.camber/bin:$PATH"
export CAMBER_API_KEY="${CAMBER_API_KEY:-b45b4ddb5925ce30e7b4d4f3ef1f6d639cfe6e04}"

echo "=============================================="
echo "ENVEL YOLO Training on CamberCloud"
echo "=============================================="

# Verify login
echo ""
echo "[1/5] Verifying Camber connection..."
camber me

# Create stash directory
echo ""
echo "[2/5] Creating stash directories..."
camber stash mkdir stash://dath2006/envel/
camber stash mkdir stash://dath2006/envel/datasets/
camber stash mkdir stash://dath2006/envel/training/

# Upload dataset
echo ""
echo "[3/5] Uploading dataset to stash (this may take a while)..."
cd /mnt/d/ENVEL
camber stash cp -r ./datasets/recodewaste/ stash://dath2006/envel/datasets/recodewaste/

# Upload training script
echo ""
echo "[4/5] Uploading training scripts..."
camber stash cp ./training/train_yolo_enhanced.py stash://dath2006/envel/training/

# Create and submit job
echo ""
echo "[5/5] Submitting training job..."
# Using MPI engine with GPU for YOLO training
camber job create \
    --engine mpi \
    --size large \
    --gpu \
    --path stash://dath2006/envel/ \
    --cmd "pip install ultralytics torch torchvision && python training/train_yolo_enhanced.py --data datasets/recodewaste/data.yaml --model yolo11l-seg.pt --epochs 150 --imgsz 1280 --batch 4"

echo ""
echo "=============================================="
echo "Training job submitted!"
echo "Monitor with: camber job status <JOB_ID>"
echo "Get logs with: camber job logs <JOB_ID>"
echo "=============================================="
