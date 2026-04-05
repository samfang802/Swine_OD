import os
import cv2
import zipfile
from tqdm.auto import tqdm

def download_data():
    """
    Downloads and unzips the dataset from Kaggle.
    """
    os.environ['KAGGLE_API_TOKEN'] = "KGAT_5394f5a67e5ae8db97e0ec5931ad72a6"
    data_dir = './data'
    os.makedirs(data_dir, exist_ok=True)
    
    print("Downloading dataset from Kaggle...")
    os.system(f'kaggle competitions download -c ntu-cvpdl-2025-hw-1 -p {data_dir}')
    
    zip_path = os.path.join(data_dir, 'ntu-cvpdl-2025-hw-1.zip')
    if os.path.exists(zip_path):
        print("Unzipping dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print("Data downloaded and extracted successfully!")
    else:
        print("Error: Zip file not found.")

def convert_to_yolo_labels():
    """
    Converts labels from GT format [img_id, x, y, w, h] to YOLO format [class, x_center, y_center, w, h].
    """
    gt_path = './data/train/gt.txt'
    img_dir = './data/train/img'
    label_dir = './data/train/labels'
    
    if not os.path.exists(gt_path):
        print(f"Error: {gt_path} not found.")
        return

    os.makedirs(label_dir, exist_ok=True)

    # Group labels by image
    annotations = {}
    with open(gt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 5:
                img_id = parts[0].zfill(8) if len(parts[0]) <= 8 else parts[0]
                if not img_id.endswith('.jpg'): 
                    img_id += '.jpg'

                x, y, w, h = map(int, parts[1:5])
                if img_id not in annotations:
                    annotations[img_id] = []
                annotations[img_id].append([x, y, w, h])

    print(f"Processing labels for {len(annotations)} images...")
    for img_name, bboxes in tqdm(annotations.items()):
        img_path = os.path.join(img_dir, img_name)
        img = cv2.imread(img_path)
        if img is None: 
            continue
        h, w, _ = img.shape
        
        txt_name = img_name.replace('.jpg', '.txt')
        output_path = os.path.join(label_dir, txt_name)
        
        with open(output_path, 'w') as f:
            for box in bboxes:
                x1, y1, wb, hb = box
                x_center = (x1 + wb / 2) / w
                y_center = (y1 + hb / 2) / h
                wn = wb / w
                hn = hb / h
                # Class 0 for 'swine'
                f.write(f"0 {x_center:.6f} {y_center:.6f} {wn:.6f} {hn:.6f}\n")

    # Rename img to images for YOLO standard
    if os.path.exists(img_dir) and not os.path.exists('./data/train/images'):
        os.rename(img_dir, './data/train/images')
        print("Renamed img/ to images/ for YOLO standard.")

if __name__ == "__main__":
    download_data()
    convert_to_yolo_labels()
    print("Data preparation finished.")
