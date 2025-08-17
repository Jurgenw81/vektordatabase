# -----------------------------
# 1. Install dependencies
# -----------------------------
# pip install faiss-cpu sentence-transformers pillow

import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from PIL import Image

# -----------------------------
# 2. Settings
# -----------------------------
IMAGE_FOLDER = "images"  # <- put your folder of images here
MODEL_NAME = "clip-ViT-B-32"  # CLIP model for text+image embeddings

# -----------------------------
# 3. Load model
# -----------------------------
model = SentenceTransformer(MODEL_NAME)

# -----------------------------
# 4. Load all images from folder
# -----------------------------
def load_images_from_folder(folder):
    image_paths = []
    images = []
    for filename in os.listdir(folder):
        if filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            path = os.path.join(folder, filename)
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
                image_paths.append(path)
            except:
                print(f"Could not load {filename}")
    return image_paths, images

image_paths, images = load_images_from_folder(IMAGE_FOLDER)
print(f"Loaded {len(images)} images from '{IMAGE_FOLDER}'")

# -----------------------------
# 5. Create embeddings
# -----------------------------
image_embeddings = model.encode(images, convert_to_numpy=True).astype("float32")

# Normalize for cosine similarity
faiss.normalize_L2(image_embeddings)

# -----------------------------
# 6. Build FAISS index
# -----------------------------
index = faiss.IndexFlatIP(image_embeddings.shape[1])
index.add(image_embeddings)

# -----------------------------
# 7. Search by text
# -----------------------------
def search_by_text(query, k=5):
    query_vec = model.encode([query]).astype("float32")
    faiss.normalize_L2(query_vec)
    D, I = index.search(query_vec, k)
    print(f"\nSearch results for text query: '{query}'")
    for idx, score in zip(I[0], D[0]):
        print(f"Score: {score:.4f} | {image_paths[idx]}")

# Example: search for boats, gliders, etc.
search_by_text("sailboat")


# -----------------------------
# 8. Search by image
# -----------------------------
def search_by_image(img_path, k=5):
    img = Image.open(img_path).convert("RGB")
    query_vec = model.encode([img]).astype("float32")
    faiss.normalize_L2(query_vec)
    D, I = index.search(query_vec, k)
    print(f"\nSearch results for image: '{img_path}'")
    for idx, score in zip(I[0], D[0]):
        print(f"Score: {score:.4f} | {image_paths[idx]}")

# Example: search by one of your own images
if len(image_paths) > 0:
    search_by_image(image_paths[0])


#search_by_image("images/01.png")