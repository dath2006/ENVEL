try:
    from ultralytics import FastSAM
    print("FastSAM available")
except ImportError:
    print("FastSAM NOT available")
