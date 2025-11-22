import torch
from ultralytics import YOLO

print("="*50)
print("GPU Test")
print("="*50)

# Check CUDA
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Test YOLO
    model = YOLO('yolov8s.pt')
    model.to('cuda')
    print(f"✅ Model on: {model.device}")
else:
    print("❌ CUDA not available!")
    print("\nTroubleshooting:")
    print("1. Check NVIDIA driver: Run 'nvidia-smi' in PowerShell")
    print("2. Verify PyTorch CUDA: torch.version.cuda should show 11.8")