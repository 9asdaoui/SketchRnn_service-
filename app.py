from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json
import os

app = Flask(__name__)
CORS(app)

# Path to pre-downloaded models
MODELS_DIR = '/app/models'




def get_model_dir(category):
    """Return the path to the model directory for a given category, supporting multiple subfolder names."""
    base_dir = os.path.join(MODELS_DIR, category)
    if not os.path.isdir(base_dir):
        return None
    # Check for common subdirs
    for subdir in ["lstm", "lstm_uncond", "layer_norm", "layer_norm_uncond"]:
        candidate = os.path.join(base_dir, subdir)
        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "model_config.json")):
            return candidate
    # Fallback: return first subdir with model_config.json
    for sub in os.listdir(base_dir):
        candidate = os.path.join(base_dir, sub)
        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "model_config.json")):
            return candidate
    return None


def sample_strokes_from_model(model_dir, num_steps=100, temperature=0.5):
    """
    Generate strokes using TensorFlow/Magenta SketchRNN checkpoint model directory. If not, return None.
    """
    try:
        import tensorflow as tf
        from magenta.models.sketch_rnn import model as sketch_rnn_model
        from magenta.models.sketch_rnn import utils as sketch_rnn_utils
        import json
        # Load model config
        config_path = os.path.join(model_dir, 'model_config.json')
        with open(config_path, 'r') as f:
            model_config = json.load(f)
        hps_model = sketch_rnn_utils.get_default_hparams()
        hps_model.parse_json_config(json.dumps(model_config))
        eval_hps = hps_model.copy()
        eval_hps.use_input_dropout = 0
        eval_hps.use_recurrent_dropout = 0
        eval_hps.use_output_dropout = 0
        eval_hps.is_training = 0
        model = sketch_rnn_model.Model(eval_hps)
        sess = tf.compat.v1.InteractiveSession()
        sess.run(tf.compat.v1.global_variables_initializer())
        # Load checkpoint
        checkpoint_path = os.path.join(model_dir, 'vector')
        sketch_rnn_utils.load_checkpoint(sess, checkpoint_path)
        # Sample strokes
        strokes = sketch_rnn_utils.sample(sess, model, seq_len=num_steps, temperature=temperature)
        sess.close()
        return strokes.tolist()
    except Exception as e:
        print(f"Error using TensorFlow/Magenta checkpoint model: {e}")
        return None

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'service': 'sketchrnn-backend'})

@app.route('/api/generate', methods=['POST'])

def generate_sketch():
    """Generate sketch strokes for a given category, with detailed error handling."""
    try:
        data = request.get_json(force=True, silent=True)
        if not data:
            print("[ERROR] No JSON payload received.")
            return jsonify({'error': 'No JSON payload received.'}), 400
        print(f"[DEBUG] Received data: {data}")
        category = data.get('category', None)
        temperature = data.get('temperature', None)
        num_steps = data.get('num_steps', None)
        if category is None:
            print("[ERROR] 'category' missing in request.")
            return jsonify({'error': "'category' missing in request."}), 400
        if temperature is None:
            print("[ERROR] 'temperature' missing in request.")
            return jsonify({'error': "'temperature' missing in request."}), 400
        if num_steps is None:
            print("[ERROR] 'num_steps' missing in request.")
            return jsonify({'error': "'num_steps' missing in request."}), 400

        # List available categories from model directories
        available_categories = [d for d in os.listdir(MODELS_DIR) if os.path.isdir(os.path.join(MODELS_DIR, d))]
        print(f"[DEBUG] Available categories: {available_categories}")
        if category not in available_categories:
            print(f"[ERROR] Invalid category: {category}")
            return jsonify({
                'error': f'Category must be one of: {available_categories}'
            }), 400

        # Load model directory
        model_dir = get_model_dir(category)
        if not model_dir:
            print(f"[ERROR] Model directory not found for category: {category}")
            return jsonify({
                'error': f'Model not found for category: {category}'
            }), 404
        print(f"[DEBUG] Using model directory: {model_dir}")
        # Generate strokes
        strokes = sample_strokes_from_model(model_dir, num_steps, temperature)
        if strokes is None:
            print(f"[ERROR] Model failed to generate strokes for category: {category}")
            return jsonify({
                'error': f'TensorFlow/Magenta checkpoint model not found or failed to load for category: {category}'
            }), 404
        print(f"[DEBUG] Successfully generated strokes for {category}.")
        return jsonify({
            'category': category,
            'strokes': strokes,
            'num_strokes': len(strokes)
        })
    except Exception as e:
        import traceback
        print(f"[EXCEPTION] {str(e)}\n{traceback.format_exc()}")
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500


@app.route('/api/categories', methods=['GET'])
def get_categories():
    """Get list of available categories from model directories"""
    categories = [d for d in os.listdir(MODELS_DIR) if os.path.isdir(os.path.join(MODELS_DIR, d))]
    return jsonify({'categories': categories})

if __name__ == '__main__':
    # Ensure models directory exists
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    app.run(host='0.0.0.0', port=5000, debug=True)