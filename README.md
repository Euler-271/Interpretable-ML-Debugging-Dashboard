# Interpretable ML Debugging Dashboard

An interactive Streamlit dashboard for inspecting model predictions, attribution maps (Grad-CAM, Saliency, Integrated Gradients), confidence drift, and performing batch analysis. Built for **interpretability and debugging**, not just benchmarking.

---

## Features

### 🔍 Single Image Analysis
- **Model Predictions**: Top-5 ImageNet predictions with confidence scores.
- **Multiple Explanations**: Visualise decision drivers using:
  - **Grad-CAM** (Class-specific)
  - **Saliency Maps**
  - **Integrated Gradients**
- **Side-by-Side View**: Compare original image vs. heatmap with an interactive **opacity slider**.
- **Confidence Tracking**: Interactive Plotly chart monitoring confidence history and drift.

### ⚔️ Model Comparison
- **Side-by-Side Inference**: Compare predictions and Grad-CAM maps from two different models (e.g., ResNet18 vs. ResNet50) simultaneously.
- **Disagreement Highlighting**: Automatically flags when models predict different labels.

### 📦 Batch Analysis
- **Bulk Processing**: Upload multiple images or a **ZIP archive**.
- **Sortable Results**: Filter predictions by confidence, correctness, or label.
- **Confusion Matrix**: Interactive heatmap showing true vs. predicted labels (requires ground truth).
- **Embedding Visualization**: **t-SNE** scatter plot of penultimate-layer embeddings, coloured by predicted class.

### ⚙️ Customization
- **Custom Models**: Upload your own `.pt` / `.pth` checkpoints (ResNet/VGG architectures supported).
- **Dark Mode**: Toggle between light and dark themes for comfortable debugging.

---

## Project Structure

```
ml_debug_dashboard/
    backend/
        __init__.py
        model_api.py          # Model wrapper (ResNet/VGG), factory, embedding extraction
        explanations.py       # Grad-CAM, Saliency, Integrated Gradients implementations
        confidence_tracker.py # Drift monitoring, anomaly detection, confusion matrix logic
    app.py                    # Main Streamlit application
    requirements.txt
    README.md
```

---

## Setup

### Prerequisites
- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd ml_debug_dashboard

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # macOS / Linux
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Running the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser at `http://localhost:8501`.

---

## Usage

1. **Select Model**: Choose a pretrained ImageNet model (ResNet18/50, VGG16) or upload a custom checkpoint in the sidebar.
2. **Analysis Mode**:
   - **Single Image**: Upload one image, check explanations, and track confidence drift.
   - **Comparison**: Select two architectures to see where they disagree.
   - **Batch**: Upload a ZIP of images to see global metrics, confusion matrices, and embedding clusters.
3. **Debug**: Use the "Debug Alerts" to find high-confidence wrong predictions or sudden confidence drops.

---

## Tech Stack

| Component   | Library                    |
|-------------|----------------------------|
| Core        | PyTorch, torchvision       |
| Dashboard   | Streamlit                  |
| Plotting    | Plotly, Matplotlib, Seaborn|
| Analytics   | scikit-learn (t-SNE, CM)   |
| Image Proc  | OpenCV, PIL                |

---

## License

MIT
