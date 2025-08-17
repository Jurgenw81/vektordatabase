import os
import torch
import numpy as np
import faiss
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
from sentence_transformers import SentenceTransformer

# Use CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer('clip-ViT-B-32', device=device)

# Folder with your images
IMAGE_FOLDER = "images"

# Image preprocessing
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

def load_image(path):
    img = Image.open(path).convert("RGB")
    return preprocess(img)

# Build index from folder
image_paths = [os.path.join(IMAGE_FOLDER, f) for f in os.listdir(IMAGE_FOLDER)
               if f.lower().endswith((".png", ".jpg", ".jpeg"))]

image_tensors = torch.stack([load_image(p) for p in image_paths])
image_embeddings = model.encode(image_tensors, convert_to_numpy=True, batch_size=8, show_progress_bar=True)

# Save to FAISS index
dim = image_embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(image_embeddings)

print(f"Indexed {len(image_paths)} images.")

def search_by_image(query_image_path, top_k=5, similarity_threshold=0.25):
    query_tensor = load_image(query_image_path).unsqueeze(0)
    query_embedding = model.encode(query_tensor, convert_to_numpy=True)

    distances, indices = index.search(query_embedding, top_k)
    distances = distances[0]
    indices = indices[0]

    # Convert distances to similarity scores (lower distance = higher similarity)
    similarities = 1 - distances / 2  # normalize roughly to 0-1

    # Filter by threshold
    results = [(image_paths[idx], similarities[i]) for i, idx in enumerate(indices)
               if similarities[i] >= similarity_threshold]

    # Display results
    fig, axes = plt.subplots(1, len(results), figsize=(15, 5))
    if len(results) == 1:
        axes = [axes]
    for ax, (path, score) in zip(axes, results):
        img = Image.open(path).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"{score:.2f}")
        ax.axis("off")
    plt.show()

# Example usage
search_by_image("query.jpg", top_k=5, similarity_threshold=0.35)
