import numpy as np
import os
import io
import pickle
import requests
from tqdm import tqdm

# Model is lazy-loaded on first use so importing this module doesn't slow down the server
_model = None


def _get_model():
    global _model
    if _model is None:
        import tensorflow as tf
        from tensorflow.keras.applications.resnet50 import ResNet50
        from tensorflow.keras.layers import GlobalAveragePooling2D
        base = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
        base.trainable = False
        _model = tf.keras.Sequential([base, GlobalAveragePooling2D()])
    return _model


def extract_features_from_bytes(img_bytes):
    from tensorflow.keras.preprocessing import image as keras_image
    from tensorflow.keras.applications.resnet50 import preprocess_input
    model = _get_model()
    img = keras_image.load_img(io.BytesIO(img_bytes), target_size=(224, 224))
    arr = keras_image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    features = model.predict(arr, verbose=0).flatten()
    return features / np.linalg.norm(features)


def extract_features(img_path):
    """Extract features from a local file path."""
    from tensorflow.keras.preprocessing import image as keras_image
    from tensorflow.keras.applications.resnet50 import preprocess_input
    model = _get_model()
    img = keras_image.load_img(img_path, target_size=(224, 224))
    arr = keras_image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    features = model.predict(arr, verbose=0).flatten()
    return features / np.linalg.norm(features)


def build_index_from_api(products):
    """
    Build (or incrementally update) the recommendation index from a product list.

    Each product dict must have:
        'id'        — unique product ID
        'image_url' — publicly accessible image URL (S3/CDN)

    Already-indexed product IDs are skipped automatically, so this is safe
    to call every night — it only processes new products.
    """
    feature_list = []
    filenames = []
    product_ids = []

    # Load existing index to do incremental update
    already_indexed = set()
    if os.path.exists('product_ids.pkl'):
        with open('product_ids.pkl', 'rb') as f:
            existing_ids = pickle.load(f)
        already_indexed = set(existing_ids)
        with open('embeddings.pkl', 'rb') as f:
            feature_list = list(pickle.load(f))
        with open('filenames.pkl', 'rb') as f:
            filenames = pickle.load(f)
        product_ids = list(existing_ids)
        print(f"Loaded {len(already_indexed)} existing embeddings. Checking for new products...")

    new_products = [p for p in products if str(p['id']) not in already_indexed]
    print(f"Found {len(new_products)} new products to index.")

    for product in tqdm(new_products):
        image_url = product.get('image_url') or product.get('imageUrl')
        if not image_url:
            print(f"  Skipping product {product['id']}: no image_url")
            continue
        try:
            resp = requests.get(image_url, timeout=15)
            resp.raise_for_status()
            features = extract_features_from_bytes(resp.content)
            feature_list.append(features)
            filenames.append(image_url)
            product_ids.append(str(product['id']))
        except Exception as e:
            print(f"  Skipping product {product['id']}: {e}")

    with open('embeddings.pkl', 'wb') as f:
        pickle.dump(feature_list, f)
    with open('filenames.pkl', 'wb') as f:
        pickle.dump(filenames, f)
    with open('product_ids.pkl', 'wb') as f:
        pickle.dump(product_ids, f)

    print(f"Index saved. Total products indexed: {len(feature_list)}")


# ── Run directly to index a local images/ folder (original one-time setup) ────
if __name__ == '__main__':
    if os.path.isdir('images'):
        local_files = [os.path.join('images', f) for f in os.listdir('images')]
        feature_list = []
        for file in tqdm(local_files):
            feature_list.append(extract_features(file))
        with open('embeddings.pkl', 'wb') as f:
            pickle.dump(feature_list, f)
        with open('filenames.pkl', 'wb') as f:
            pickle.dump(local_files, f)
        print("Done. Note: no product_ids.pkl written — run index_updater.py to build a full API-backed index.")
    else:
        print("No 'images/' folder found. Use index_updater.py to build the index from your API.")
