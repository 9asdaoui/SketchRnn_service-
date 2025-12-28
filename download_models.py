import requests
import json
import os

# Base URL for SketchRNN models
BASE_URL = "https://storage.googleapis.com/quickdraw-models/sketchRNN/large_models/"

# Categories to download
CATEGORIES = ['cat', 'dog']

# Models directory
MODELS_DIR = '/app/models'

def download_model(category):
    """Download a SketchRNN model for a given category"""
    url = f"{BASE_URL}{category}.gen.json"
    output_path = os.path.join(MODELS_DIR, f"{category}.json")
    
    print(f"Downloading {category} model...")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        model_data = response.json()
        
        with open(output_path, 'w') as f:
            json.dump(model_data, f)
        
        print(f"✓ Downloaded {category} model successfully")
        return True
    except Exception as e:
        print(f"✗ Failed to download {category} model: {e}")
        return False

if __name__ == '__main__':
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    print("Starting model downloads...")
    print(f"Models will be saved to: {MODELS_DIR}")
    
    for category in CATEGORIES:
        download_model(category)
    
    print("\nDownload complete!")
    
    # List downloaded models
    if os.path.exists(MODELS_DIR):
        models = [f for f in os.listdir(MODELS_DIR) if f.endswith('.json')]
        print(f"Available models: {models}")