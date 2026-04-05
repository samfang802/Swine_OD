import os
import glob
import pandas as pd
import torch
from tqdm.auto import tqdm
from ultralytics import YOLO

def run_inference():
    """
    Load the best model and predict bounding boxes on the test set.
    """
    # Configure device
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load model
    model_path = './weights/best.pt'
    if not os.path.exists(model_path):
        # Default fallback in case the weights aren't moved yet
        model_path = './yolo11s/exp1/weights/best.pt'
        if not os.path.exists(model_path):
            print(f"Error: Could not find model at {model_path}")
            return

    model = YOLO(model_path)
    model.eval()

    test_img_dir = './data/test/img'
    test_images = sorted(glob.glob(os.path.join(test_img_dir, '*.jpg')))

    submission_results = []
    print(f"Processing {len(test_images)} images for submission...")

    with torch.no_grad():
        for img_path in tqdm(test_images):
            img_id = os.path.basename(img_path).replace('.jpg', '')
            
            # Run inference
            results = model.predict(source=img_path, conf=0.01, device=device, verbose=False)

            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # Get coordinates in xyxy format
                    xyxy = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().item()

                    x1, y1, x2, y2 = xyxy
                    w = x2 - x1
                    h = y2 - y1

                    submission_results.append([
                        img_id,
                        round(float(conf), 4),
                        round(float(x1), 2),
                        round(float(y1), 2),
                        round(float(w), 2),
                        round(float(h), 2)
                    ])

    # Save to CSV
    columns = ['img_id', 'conf', 'bb_left', 'bb_top', 'bb_width', 'bb_height']
    df_sub = pd.DataFrame(submission_results, columns=columns)
    submission_name = 'submission.csv'
    df_sub.to_csv(submission_name, index=False, header=True)
    print(f"Submission results saved to {submission_name}")

if __name__ == "__main__":
    run_inference()
