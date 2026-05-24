import json
import csv
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
import cv2

# ═══════════════════════════════════════════════
#  SETTINGS
# ═══════════════════════════════════════════════
MODEL_PATH  = "models/best.pt"
IMAGES_DIR  = "images"
RESULTS_DIR = "results"
CONF        = 0.25
IOU         = 0.40
# ═══════════════════════════════════════════════

def run():
    print("\n" + "="*50)
    print("   Warehouse Shelf Inventory Counter")
    print("="*50 + "\n")

    if not Path(MODEL_PATH).exists():
        print(f"  ERROR: Model not found at '{MODEL_PATH}'")
        return

    print("  Loading AI model... ", end="", flush=True)
    model = YOLO(MODEL_PATH)
    print("done.\n")

    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    images = sorted([
        p for p in Path(IMAGES_DIR).iterdir()
        if p.suffix.lower() in valid_exts
    ])

    if not images:
        print(f"  No images found in '{IMAGES_DIR}/' folder.")
        return

    print(f"  Found {len(images)} image(s).\n")
    print("-" * 50)

    all_reports = []
    csv_rows    = []

    for img_path in images:
        print(f"\n  Processing: {img_path.name}")

        # Check image is readable before running model
        test = cv2.imread(str(img_path))
        if test is None:
            print(f"  Skipping {img_path.name} — cannot be read (corrupted or unsupported format)")
            continue
        results = model(str(img_path), conf=CONF, iou=IOU, verbose=False)
        result  = results[0]
        names   = model.names

        counts     = {}
        detections = []

        for box in result.boxes:
            cls_id     = int(box.cls[0])
            label      = names[cls_id]
            confidence = round(float(box.conf[0]), 3)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w = x2 - x1
            h = y2 - y1

            counts[label] = counts.get(label, 0) + 1

            detections.append({
                "label":      label,
                "confidence": confidence,
                "bbox_xywh":  [x1, y1, w, h]
            })

            csv_rows.append({
                "image":      img_path.name,
                "label":      label,
                "confidence": confidence,
                "x":          x1,
                "y":          y1,
                "width":      w,
                "height":     h,
                "timestamp":  datetime.now().isoformat()
            })

        total = sum(counts.values())

        print(f"  Total items detected: {total}")
        if counts:
            for lbl, cnt in sorted(counts.items(), key=lambda x: -x[1]):
                bar = "█" * min(cnt, 40)
                print(f"    {lbl:<28} {bar}  ({cnt})")
        else:
            print("  Nothing detected — will try lower confidence...")
            # Auto-retry with lower confidence
            results2 = model(str(img_path), conf=0.10, iou=IOU, verbose=False)
            result   = results2[0]
            for box in result.boxes:
                cls_id     = int(box.cls[0])
                label      = names[cls_id]
                confidence = round(float(box.conf[0]), 3)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w = x2 - x1
                h = y2 - y1
                counts[label] = counts.get(label, 0) + 1
                detections.append({
                    "label":      label,
                    "confidence": confidence,
                    "bbox_xywh":  [x1, y1, w, h]
                })
            total = sum(counts.values())
            print(f"  Retry result — Total items: {total}")
            for lbl, cnt in sorted(counts.items(), key=lambda x: -x[1]):
                bar = "█" * min(cnt, 40)
                print(f"    {lbl:<28} {bar}  ({cnt})")

        annotated = result.plot()
        out_name  = f"result_{img_path.stem}.jpg"
        out_path  = Path(RESULTS_DIR) / out_name
        cv2.imwrite(str(out_path), annotated)
        print(f"  Saved → results/{out_name}")

        all_reports.append({
            "image":       img_path.name,
            "timestamp":   datetime.now().isoformat(),
            "total_items": total,
            "counts":      counts,
            "detections":  detections
        })

    # Save JSON
    json_path = Path(RESULTS_DIR) / "inventory_report.json"
    with open(json_path, "w") as f:
        json.dump(all_reports, f, indent=2)

    # Save CSV
    csv_path = Path(RESULTS_DIR) / "inventory_report.csv"
    if csv_rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)

    print("\n" + "="*50)
    print("  ALL DONE!")
    print(f"  Annotated images → results/result_*.jpg")
    print(f"  JSON report      → results/inventory_report.json")
    print(f"  CSV report       → results/inventory_report.csv")
    print("="*50 + "\n")

if __name__ == "__main__":
    run()