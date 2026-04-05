import os
import torch
from ultralytics import YOLO

def train_model():
    """
    Initializes and trains the YOLOv11s model.
    """
    # Check for GPU availability
    device = '0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load model
    model = YOLO('yolo11s.pt')

    # Training arguments
    train_args = {
        'data': 'config.yaml',
        'epochs': 30,
        'imgsz': 480,
        'batch': 16,
        'plots': True,
        'project': 'yolo11s',
        'name': 'exp1',
        'exist_ok': True,
        'pretrained': True,
        'optimizer': 'auto',
        'device': device
    }

    # Start training
    print("Starting training...")
    results = model.train(**train_args)

    # Perform validation
    print("Performing validation...")
    val_results = model.val()
    
    print("Training and Validation completed.")
    
    # Export best model
    best_weights = os.path.join(train_args['project'], train_args['name'], 'weights', 'best.pt')
    if os.path.exists(best_weights):
        os.makedirs('./weights', exist_ok=True)
        import shutil
        shutil.copy(best_weights, './weights/best.pt')
        print(f"Best weights moved to ./weights/best.pt")
    
    return results

if __name__ == "__main__":
    train_model()
