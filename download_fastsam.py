from ultralytics import FastSAM
import os

# Check if we can init FastSAM (triggers download if needed)
try:
    model = FastSAM('FastSAM-s.pt') # Using small model for speed test first
    print("FastSAM-s loaded/downloaded successfully")
except Exception as e:
    print(f"Error loading FastSAM: {e}")
