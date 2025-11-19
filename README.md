# 🎵 Music Genre Classification with Pure LSTM

A complete music genre classification system using a **pure LSTM neural network** trained on the GTZAN dataset. This project includes model training, a FastAPI backend, and a beautiful web interface for testing with support for real-time audio upload and analysis.

## � Dataset Source

This project uses the **GTZAN Dataset** for Music Genre Classification:

**Original Paper:** Tzanetakis, George, and Perry Cook. "Musical genre classification of audio signals." IEEE Transactions on speech and audio processing 10.5 (2002): 293-302.

**Dataset Source:** [GTZAN Dataset on Kaggle](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification/)

**Citation:**
```
@misc{GTZAN_Kaggle,
  title={GTZAN Dataset - Music Genre Classification},
  author={Andrada Olteanu},
  year={2019},
  publisher={Kaggle},
  url={https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification/}
}

@article{tzanetakis2002musical,
  title={Musical genre classification of audio signals},
  author={Tzanetakis, George and Cook, Perry},
  journal={IEEE Transactions on speech and audio processing},
  volume={10},
  number={5},
  pages={293--302},
  year={2002},
  publisher={IEEE}
}
```

## �🌟 Features

- **Pure LSTM Architecture**: Uses only LSTM layers (no RNN, GRU, CNN, or Transformer components)
- **10 Genre Classification**: Blues, Classical, Country, Disco, Hip-hop, Jazz, Metal, Pop, Reggae, Rock
- **Real-time Audio Upload**: Upload your own audio files for instant genre prediction
- **Audio Playback**: Listen to audio samples while viewing predictions
- **FastAPI Backend**: RESTful API for model inference
- **Modern Web Interface**: Clean, responsive UI with audio player integration
- **Feature Storage**: Save and review uploaded audio features
- **Multi-format Support**: WAV, MP3, OGG, FLAC, M4A, AAC, and more

## 📁 Project Structure

```
.
├── Data/                          # GTZAN dataset
│   ├── features_30_sec.csv       # Audio features (30-second samples)
│   ├── features_3_sec.csv        # Audio features (3-second samples)
│   ├── genres_original/          # Original audio files
│   └── images_original/          # Spectrogram images
├── model.py                       # Pure LSTM model architecture
├── train.py                       # Training script
├── app.py                         # FastAPI backend
├── index.html                     # Frontend interface
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py
```

This will:
- Load and preprocess the GTZAN dataset
- Train a pure LSTM model for 50 epochs
- Save the best model as `best_model.pth`
- Save preprocessing objects (`label_encoder.pkl`, `scaler.pkl`)
- Generate model metadata (`model_metadata.json`)

Training takes approximately **5-15 minutes** depending on your hardware.

### 3. Start the Backend Server

```bash
python app.py
```

Or use uvicorn directly:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

### 4. Open the Frontend

Simply open `index.html` in your web browser:

```bash
# On Linux
xdg-open index.html

# On macOS
open index.html

# On Windows
start index.html
```

Or double-click the `index.html` file.

## 🎯 Usage

### Web Interface

1. **Select a Sample**: Choose an audio sample from the dropdown menu
2. **Predict**: Click the "Predict Genre" button
3. **View Results**: See the predicted genre, confidence score, and probability distribution

### API Endpoints

#### Get Model Info
```bash
curl http://localhost:8000/info
```

#### Predict from Sample
```bash
curl -X POST http://localhost:8000/predict_sample \
  -H "Content-Type: application/json" \
  -d '{"sample_index": 0}'
```

#### Get Available Samples
```bash
curl http://localhost:8000/samples
```

#### Health Check
```bash
curl http://localhost:8000/health
```

## 🧠 Model Architecture

The Pure LSTM Classifier consists of:

1. **LSTM Layers**: 
   - 2 stacked LSTM layers
   - Hidden size: 128
   - Input size: 57 features
   - Dropout: 0.3

2. **Fully Connected Layers**:
   - FC1: 128 → 64 (with ReLU activation)
   - FC2: 64 → 10 (output layer)

3. **Total Parameters**: ~170K

### Input Features (57 total)

The model uses audio features extracted from 30-second clips:
- **Spectral Features**: Chroma STFT, RMS, Spectral Centroid, Bandwidth, Rolloff, Zero Crossing Rate
- **Harmonic Features**: Harmony and Perceptr
- **Temporal Features**: Tempo
- **MFCCs**: 20 Mel-Frequency Cepstral Coefficients (mean and variance for each)

## 📊 Performance

Expected performance metrics:
- **Test Accuracy**: ~70-85% (typical for GTZAN dataset)
- **Training Time**: 5-15 minutes (CPU), 2-5 minutes (GPU)
- **Inference Time**: <50ms per sample

## 🎨 Frontend Features

- **Modern Design**: Gradient backgrounds with glassmorphism effects
- **Responsive Layout**: Works on desktop and mobile devices
- **Real-time Updates**: Dynamic probability bars with animations
- **Visual Feedback**: Color-coded results (correct/incorrect predictions)
- **User-Friendly**: Simple, intuitive interface

## 🔧 Configuration

You can modify hyperparameters in `train.py`:

```python
INPUT_SIZE = 57          # Number of features
HIDDEN_SIZE = 128        # LSTM hidden dimension
NUM_LAYERS = 2           # Number of LSTM layers
NUM_CLASSES = 10         # Number of genres
DROPOUT = 0.3           # Dropout rate
BATCH_SIZE = 32         # Training batch size
NUM_EPOCHS = 50         # Training epochs
LEARNING_RATE = 0.001   # Adam optimizer learning rate
```

## 📝 API Documentation

Once the server is running, visit:
- **Interactive Docs**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc

## 🐛 Troubleshooting

### Model Not Found Error
Make sure you've trained the model first:
```bash
python train.py
```

### CORS Issues
The backend allows all origins by default. If you face CORS issues, check the CORS middleware configuration in `app.py`.

### Port Already in Use
Change the port in `app.py`:
```python
uvicorn.run(app, host="0.0.0.0", port=8001)  # Use different port
```

And update the API_URL in `index.html`:
```javascript
const API_URL = 'http://localhost:8001';
```

## 📦 Generated Files

After training, the following files will be created:

- `best_model.pth` - Trained model weights
- `label_encoder.pkl` - Label encoder for genres
- `scaler.pkl` - Feature scaler
- `model_metadata.json` - Model configuration and metrics

## 🎓 Dataset Citation

```
@misc{GTZAN,
  title={GTZAN Dataset - Music Genre Classification},
  author={George Tzanetakis},
  year={2002},
  howpublished={\url{http://marsyas.info/downloads/datasets.html}}
}
```

## 📄 License

This project is provided for educational purposes. The GTZAN dataset has its own licensing terms.

## 🤝 Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## 💡 Tips

1. **GPU Acceleration**: The model automatically uses CUDA if available
2. **Overfitting**: If you see overfitting, increase dropout or reduce model size
3. **Better Performance**: Try increasing `HIDDEN_SIZE` or `NUM_LAYERS`
4. **Faster Training**: Reduce `NUM_EPOCHS` for quick testing

## 🎉 Enjoy!

Happy music genre classification! 🎵🎸🎹
