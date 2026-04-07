from ultralytics import YOLO
from pathlib import Path

def train_custom_model(weights_path='yolo26s.pt', data_config='dataset.yaml', epochs=50, batch_size=8, device='cpu', clear_cache=True):
    # 0. Clear old YOLO dataset caches to prevent stale label errors
    # Note: This cache clearing is hardcoded and might need adjustment if your dataset name changes.
    cache_dir = Path('bottle_dataset_V0-V3_YOLO') 
    if clear_cache and cache_dir.exists():
        print("Clearing old dataset cache...")
        for cache_file in cache_dir.rglob('*.cache'):
            cache_file.unlink()

    # 1. Load the model. This can be the base model or a previously trained one.
    model = YOLO(weights_path)

    # 2. Start the fine-tuning process
    print(f"Starting training from weights: {weights_path}")
    results = model.train(
        data=data_config,
        epochs=epochs,
        imgsz=640,
        batch=batch_size,
        device=device,
        plots=True
    )
    print("Training complete. Final weights saved in the 'runs/detect/' directory.")

if __name__ == '__main__':
    # --- Configuration ---
    
    # For the FIRST training run (Phase 1), start with the base model.
    # resume_weights = 'yolo26s.pt'
    
    # For the SECOND training run (Phase 2), start with the weights from your first model!
    # This continues the learning process.
    # resume_weights = r'runs/detect/YOLO26s_V0_V1/weights/best.pt' #<-- IMPORTANT: Update this path
    
    resume_weights = 'yolo26n.pt'
    
    data_file = 'dataset.yaml'
    
    train_custom_model(
        weights_path=resume_weights, 
        data_config=data_file,
        epochs=50,
        batch_size=8,
        device='cpu' # Change to '0' for GPU
    )