# Interpretable ML Debugging Dashboard

An interactive Streamlit dashboard for inspecting model predictions, attribution maps (Grad-CAM, Saliency, Integrated Gradients), confidence drift, and performing batch analysis. Built for interpretability and debugging, not simply benchmarking.

---

## Features

### Single Image Analysis
- **Model Predictions**: View top-5 ImageNet predictions with confidence scores.
- **Multiple Explanations**: Visualize decision drivers using Grad-CAM, Saliency Maps, and Integrated Gradients.
- **Side-by-Side View**: Compare the original image against the heatmap overlay with an interactive opacity slider.
- **Confidence Tracking**: Monitor prediction confidence history and drift using interactive charts.

### Model Comparison
- **Side-by-Side Inference**: Compare predictions and Grad-CAM maps from two different models (e.g., ResNet18 vs. ResNet50) simultaneously.
- **Disagreement Highlighting**: Automatically flags instances where models predict different labels.

### Batch Analysis
- **Bulk Processing**: Upload multiple images or a ZIP archive for analysis.
- **Sortable Results**: Filter predictions by confidence, correctness, or label.
- **Confusion Matrix**: View an interactive heatmap showing true vs. predicted labels (requires ground truth).
- **Embedding Visualization**: Explore penultimate-layer embeddings via t-SNE scatter plots, colored by predicted class.

### Customization
- **Custom Models**: Upload custom .pt / .pth checkpoints (ResNet/VGG architectures supported).
- **Dark Mode**: Switch between light and dark themes for comfortable viewing.

---

## Project Structure

```
ml_debug_dashboard/
    backend/
        __init__.py
        model_api.py          # Model wrapper, factory, and embedding extraction
        explanations.py       # Attribution method implementations
        confidence_tracker.py # Drift monitoring and anomaly detection logic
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

1. **Select Model**: Choose a pretrained ImageNet model or upload a custom checkpoint via the sidebar.
2. **Analysis Mode**:
   - **Single Image**: Analyze individual images for explanations and confidence drift.
   - **Comparison**: Compare two architectures to identify disagreements.
   - **Batch**: Process multiple images to view aggregate metrics and embeddings.
3. **Debug**: Utilize "Debug Alerts" to identify high-confidence incorrect predictions.

---

## Tech Stack

| Component   | Library                    |
|-------------|----------------------------|
| Core        | PyTorch, torchvision       |
| Dashboard   | Streamlit                  |
| Plotting    | Plotly, Matplotlib, Seaborn|
| Analytics   | scikit-learn               |
| Image Proc  | OpenCV, PIL                |

---

## License

MIT
