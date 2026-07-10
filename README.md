# AI Product Intelligence System

This repository contains the implementation of an AI-powered Product Intelligence System. The system understands products from fashion images, creates a clean catalog of unique products, retrieves relevant products from text queries, and generates visually matching complementary product recommendations.

---

## Features

### 1. Smart Product Recommendation Engine 
- **Problem**: Traditional visual search finds similar items, but e-commerce systems need to recommend complementary items (e.g., matching shoes with socks, watches, or bags).
- **Implementation**:
  - Implements a style-association graph linking product categories (e.g., `Sports Shoes` -> `Socks`, `Watches`, `Backpacks`).
  - Uses CLIP image embeddings to perform a cross-category visual search, selecting items in target categories that are visually most compatible with the query item.

### 2. Unique Product Catalog Creation 
- **Problem**: E-commerce platforms often host duplicate or near-duplicate product listings uploaded by different sellers.
- **Implementation**:
  - Computes pairwise cosine similarity of product image embeddings.
  - Groups duplicates using **DBSCAN** clustering ($eps=0.08$, corresponding to similarity $> 0.92$).
  - Drops near-duplicates to generate a clean, unique product catalog.

### 3. Reverse Product Search
- **Problem**: Allow users to search the visual product catalog using natural language text queries (e.g., "blue casual shirt").
- **Implementation**:
  - Embeds the textual search query into CLIP's joint text-image latent space.
  - Ranks the product images based on cosine similarity to the query embedding and displays the top K results.

---

## Project Structure

```text
ai_product_intelligence/
│
├── fashion_product_intelligence.ipynb   # Main Jupyter notebook with code and visual outputs
├── report.md                             # Summary report explaining the tasks and results
├── README.md                             # This file
├── submission.zip                        # Bundled zip for homework submission
│
└── screenshots/                          # Visual output images
    ├── search_results.png
    ├── duplicate_clusters.png
    └── recommendations.png
```

---

## Getting Started

### Prerequisites
Install the required packages using pip:
```bash
pip install torch torchvision datasets sentence-transformers open-clip-torch Pillow pandas scikit-learn matplotlib tqdm ipykernel tf-keras
```

### Dataset
The project uses the **Fashion Product Images (Small)** dataset, loaded programmatically via its Hugging Face dataset mirror:
- Dataset ID: `ashraq/fashion-product-images-small`
- This mirror hosts the exact 44,400+ fashion products and metadata from the original Kaggle challenge.

### Run the Notebook
Open the project directory in your terminal or Jupyter environment and start the notebook:
```bash
jupyter notebook fashion_product_intelligence.ipynb
```
Select **Cell -> Run All** to run all steps. The notebook contains pre-cached results that will load and execute.

---

## Verification and Results
Visual results are saved under the `screenshots/` directory:
- **Text Search**: Inputting `"blue casual shirt"` retrieves the highest similarity blue shirts.
- **Deduplication**: Identifies and removes duplicate items, resulting in a cleaner catalog.
- **Recommendations**: Inputting a pair of running shoes recommends visually compatible socks, sports watch, and backpacks.
