# Interpretable ML Debugging Dashboard

An interactive Streamlit dashboard for inspecting model predictions,
attribution maps (Grad-CAM), confidence drift, and high-confidence incorrect
predictions. Built for **debugging**, not benchmarking.

---

## Features

- **Model Predictions** — Upload an image and get top-5 ImageNet predictions
  from a pretrained ResNet18.
- **Grad-CAM Attribution** — Visualise which image regions drive the model's
  decision via Grad-CAM overlays.
- **Confidence Drift Tracking** — Monitor rolling confidence averages,
  variance, sudden drops and spikes across successive predictions.
- **Debug Alerts** — Automatic flagging of high-confidence wrong predictions,
  sudden confidence collapse, and variance spikes.
- **Suspicious Predictions Table** — Aggregated view of all anomalous
  predictions for quick triage.

---

## Project Structure

```
ml_debug_dashboard/
    backend/
        __init__.py
        model_api.py          # ResNet18 wrapper with predict / predict_proba
        explanations.py       # Grad-CAM generation and overlay
        confidence_tracker.py # Rolling confidence monitoring and anomaly detection
    app.py                    # Streamlit dashboard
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

1. **Upload an image** — Use the file uploader in the left panel (JPG, PNG, or
   WebP).
2. **Inspect predictions** — The predicted label, confidence score, and top-5
   predictions appear immediately.
3. **View Grad-CAM** — The right panel shows a heatmap overlay highlighting the
   most influential regions.
4. **Track confidence drift** — Upload multiple images in sequence. The
   confidence history chart tracks changes over time.
5. **Provide ground truth** — Optionally enter the true label in the text input
   to enable correctness tracking and anomaly detection.
6. **Review alerts** — The bottom section flags suspicious predictions and shows
   a filterable table.

---

## How to Extend

### Use a Different Model

Edit `backend/model_api.py`:
- Replace `models.resnet18(...)` with any `torchvision` model.
- Update the `target_layer_name` in `explanations.py` to match the new model's
  last convolutional layer.

### Add a Time-Series Classifier

Implement a second `ModelAPI` subclass that wraps a 1-D convolutional or
recurrent model. The `predict` / `predict_proba` interface stays the same.

### Custom Anomaly Rules

Edit `backend/confidence_tracker.py`:
- Adjust thresholds (`drop_threshold`, `variance_threshold`,
  `high_conf_threshold`) in the `ConfidenceTracker` constructor.
- Add new detection logic in `detect_anomaly()`.

### Deploy

For production hosting, wrap with Docker or deploy on Streamlit Community Cloud:

```bash
# Dockerfile example
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

---

## Tech Stack

| Component   | Library                    |
|-------------|----------------------------|
| Model       | PyTorch, torchvision       |
| Explanations| Grad-CAM (custom impl.)    |
| Dashboard   | Streamlit                  |
| Visualisation| Matplotlib, OpenCV        |
| Tracking    | NumPy, scikit-learn        |

---

## License

MIT
