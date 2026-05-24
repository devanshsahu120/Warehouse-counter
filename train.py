from ultralytics import YOLO

print("\n" + "="*50)
print("  SKU-110K Training — Warehouse Counter")
print("  Estimated time: 3-6 hours on M-series")
print("  Leave Terminal open and let it run")
print("="*50 + "\n")

# Load base model
model = YOLO("models/yolov8n.pt")

# Train on SKU-110K
# Ultralytics auto-downloads the dataset on first run
results = model.train(
    data="SKU-110K.yaml",        # auto-downloads SKU-110K (~3.5 GB)
    epochs=30,              # 30 is enough for good results
    imgsz=640,
    batch=4,                # safe for 8 GB RAM
    device="mps",           # uses your M-series GPU
    workers=2,
    patience=10,            # stops early if no improvement
    save=True,
    project="runs",
    name="shelf_training",
    exist_ok=True,
    verbose=True
)

print("\n" + "="*50)
print("  Training complete!")
print("  Your trained model is saved at:")
print("  runs/shelf_training/weights/best.pt")
print("="*50 + "\n")