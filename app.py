from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import torch
import pickle
import json
import numpy as np
from typing import List, Dict
import pandas as pd
from model import PureLSTMClassifier
import os
import librosa
import tempfile

app = FastAPI(title="Music Genre Classification API", version="1.0.0")

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and preprocessing objects
model = None
label_encoder = None
scaler = None
metadata = None
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Create directory for storing uploaded audio features
UPLOAD_FEATURES_DIR = "uploaded_features"
os.makedirs(UPLOAD_FEATURES_DIR, exist_ok=True)

class PredictionRequest(BaseModel):
    features: List[float]

class PredictionResponse(BaseModel):
    predicted_genre: str
    confidence: float
    all_probabilities: Dict[str, float]

class SampleRequest(BaseModel):
    sample_index: int

@app.on_event("startup")
async def load_model():
    """Load model and preprocessing objects on startup"""
    global model, label_encoder, scaler, metadata
    
    try:
        # Load metadata
        with open('outputs/model_metadata.json', 'r') as f:
            metadata = json.load(f)
        
        # Load label encoder
        with open('outputs/label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        
        # Load scaler
        with open('outputs/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Initialize and load model
        model = PureLSTMClassifier(
            input_size=metadata['input_size'],
            hidden_size=metadata['hidden_size'],
            num_layers=metadata['num_layers'],
            num_classes=metadata['num_classes'],
            dropout=metadata['dropout']
        ).to(device)
        
        model.load_state_dict(torch.load('outputs/best_model.pth', map_location=device))
        model.eval()
        
        print("✓ Model and preprocessing objects loaded successfully!")
        print(f"✓ Device: {device}")
        print(f"✓ Model accuracy: {metadata['final_test_accuracy']:.2f}%")
        
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        raise e

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Music Genre Classification API",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": model is not None,
        "available_genres": metadata['genres'] if metadata else None
    }

@app.get("/info")
async def get_model_info():
    """Get model information and metadata"""
    if metadata is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return {
        "model_type": "Pure LSTM",
        "input_size": metadata['input_size'],
        "hidden_size": metadata['hidden_size'],
        "num_layers": metadata['num_layers'],
        "num_classes": metadata['num_classes'],
        "genres": metadata['genres'],
        "test_accuracy": metadata['final_test_accuracy'],
        "device": str(device)
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_genre(request: PredictionRequest):
    """Predict genre from audio features"""
    if model is None or scaler is None or label_encoder is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Validate input
        if len(request.features) != metadata['input_size']:
            raise HTTPException(
                status_code=400,
                detail=f"Expected {metadata['input_size']} features, got {len(request.features)}"
            )
        
        # Preprocess features
        features = np.array(request.features).reshape(1, -1)
        features_scaled = scaler.transform(features)
        
        # Convert to tensor and add sequence dimension
        features_tensor = torch.FloatTensor(features_scaled).unsqueeze(1).to(device)
        
        # Make prediction
        with torch.no_grad():
            probabilities = model.predict(features_tensor)
            probs = probabilities.cpu().numpy()[0]
            predicted_idx = np.argmax(probs)
            predicted_genre = label_encoder.inverse_transform([predicted_idx])[0]
            confidence = float(probs[predicted_idx])
        
        # Create probability dictionary
        all_probs = {
            genre: float(prob)
            for genre, prob in zip(metadata['genres'], probs)
        }
        
        return PredictionResponse(
            predicted_genre=predicted_genre,
            confidence=confidence,
            all_probabilities=all_probs
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/samples")
async def get_available_samples():
    """Get list of available test samples from the dataset"""
    try:
        df = pd.read_csv('Data/features_30_sec.csv')
        samples = []
        
        # Group samples by genre to ensure diversity
        genre_counts = {}
        
        for idx, row in df.iterrows():
            genre = row['label']
            if genre not in genre_counts:
                genre_counts[genre] = 0
            
            # Limit to 10 samples per genre for display (100 total)
            if genre_counts[genre] < 10:
                samples.append({
                    "index": idx,
                    "filename": row['filename'],
                    "actual_genre": genre
                })
                genre_counts[genre] += 1
        
        # Sort by genre then filename for organized display
        samples.sort(key=lambda x: (x['actual_genre'], x['filename']))
        
        return {
            "total_samples": len(df), 
            "samples": samples,
            "genres_represented": list(genre_counts.keys())
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading samples: {str(e)}")

@app.get("/audio/{genre}/{filename}")
async def get_audio_file(genre: str, filename: str):
    """Serve audio files from the dataset"""
    try:
        # Construct the file path
        audio_path = f"Data/genres_original/{genre}/{filename}"
        
        # Check if file exists
        if not os.path.exists(audio_path):
            raise HTTPException(status_code=404, detail="Audio file not found")
        
        # Return the audio file
        return FileResponse(
            audio_path,
            media_type="audio/wav",
            headers={
                "Accept-Ranges": "bytes",
                "Content-Disposition": f'inline; filename="{filename}"'
            }
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error serving audio: {str(e)}")

@app.post("/predict_sample")
async def predict_from_sample(request: SampleRequest):
    """Predict genre from a sample in the dataset"""
    if model is None or scaler is None or label_encoder is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Load dataset
        df = pd.read_csv('Data/features_30_sec.csv')
        
        if request.sample_index < 0 or request.sample_index >= len(df):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid sample index. Must be between 0 and {len(df)-1}"
            )
        
        # Get sample
        sample = df.iloc[request.sample_index]
        actual_genre = sample['label']
        filename = sample['filename']
        
        # Extract features (exclude filename, length, and label)
        features = sample.drop(['filename', 'length', 'label']).values
        
        # Preprocess and predict
        features_scaled = scaler.transform(features.reshape(1, -1))
        features_tensor = torch.FloatTensor(features_scaled).unsqueeze(1).to(device)
        
        with torch.no_grad():
            probabilities = model.predict(features_tensor)
            probs = probabilities.cpu().numpy()[0]
            predicted_idx = np.argmax(probs)
            predicted_genre = label_encoder.inverse_transform([predicted_idx])[0]
            confidence = float(probs[predicted_idx])
        
        # Create probability dictionary
        all_probs = {
            genre: float(prob)
            for genre, prob in zip(metadata['genres'], probs)
        }
        
        return {
            "filename": filename,
            "actual_genre": actual_genre,
            "predicted_genre": predicted_genre,
            "confidence": confidence,
            "correct": predicted_genre == actual_genre,
            "all_probabilities": all_probs
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device)
    }

@app.get("/uploaded_features")
async def get_uploaded_features():
    """Get list of all saved uploaded audio features"""
    try:
        if not os.path.exists(UPLOAD_FEATURES_DIR):
            return {"total": 0, "features": []}
        
        feature_files = [f for f in os.listdir(UPLOAD_FEATURES_DIR) if f.endswith('.json')]
        features_list = []
        
        for filename in sorted(feature_files, reverse=True):  # Most recent first
            filepath = os.path.join(UPLOAD_FEATURES_DIR, filename)
            with open(filepath, 'r') as f:
                data = json.load(f)
                features_list.append({
                    "saved_filename": filename,
                    "original_filename": data.get("filename"),
                    "timestamp": data.get("timestamp"),
                    "predicted_genre": data.get("predicted_genre"),
                    "confidence": data.get("confidence")
                })
        
        return {
            "total": len(features_list),
            "features": features_list
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading features: {str(e)}")

@app.get("/uploaded_features/{filename}")
async def get_uploaded_feature_detail(filename: str):
    """Get detailed information about a specific uploaded audio's features"""
    try:
        filepath = os.path.join(UPLOAD_FEATURES_DIR, filename)
        
        if not os.path.exists(filepath):
            raise HTTPException(status_code=404, detail="Feature file not found")
        
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error loading feature: {str(e)}")

def extract_features_from_audio(audio_path: str) -> np.ndarray:
    """
    Extract 57 audio features from an audio file.
    This matches the features used in training (features_30_sec.csv).
    """
    try:
        print(f"[INFO] Starting feature extraction for: {audio_path}")
        
        # Try to load audio file with librosa
        # For M4A files, this requires FFmpeg to be installed
        try:
            print(f"[INFO] Loading audio file...")
            y, sr = librosa.load(audio_path, duration=30, sr=None)  # Load up to 30 seconds
            print(f"[INFO] Audio loaded successfully. Sample rate: {sr}, Duration: {len(y)/sr:.2f}s")
        except Exception as load_error:
            # Check if it's an M4A file and provide helpful error message
            if audio_path.lower().endswith(('.m4a', '.aac')):
                raise Exception(
                    "M4A/AAC format requires FFmpeg. Please install: "
                    "Ubuntu/Debian: sudo apt-get install ffmpeg | "
                    "MacOS: brew install ffmpeg | "
                    "Or convert file to WAV/MP3 format. "
                    f"Original error: {str(load_error)}"
                )
            else:
                raise Exception(f"Failed to load audio file: {str(load_error)}")
        
        # Resample to 22050 Hz if needed (standard for music analysis)
        if sr != 22050:
            print(f"[INFO] Resampling from {sr} Hz to 22050 Hz...")
            y = librosa.resample(y, orig_sr=sr, target_sr=22050)
            sr = 22050
        
        # Initialize feature list
        features = []
        
        print(f"[INFO] Extracting features...")
        
        # 1. Chroma STFT
        chroma_stft = librosa.feature.chroma_stft(y=y, sr=sr)
        features.extend([np.mean(chroma_stft), np.var(chroma_stft)])
        
        # 2. RMS (Energy)
        rms = librosa.feature.rms(y=y)
        features.extend([np.mean(rms), np.var(rms)])
        
        # 3. Spectral Centroid
        spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        features.extend([np.mean(spectral_centroid), np.var(spectral_centroid)])
        
        # 4. Spectral Bandwidth
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        features.extend([np.mean(spectral_bandwidth), np.var(spectral_bandwidth)])
        
        # 5. Spectral Rolloff
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        features.extend([np.mean(rolloff), np.var(rolloff)])
        
        # 6. Zero Crossing Rate
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y)
        features.extend([np.mean(zero_crossing_rate), np.var(zero_crossing_rate)])
        
        # 7. Harmony and Perceptr
        harmony = librosa.effects.harmonic(y)
        features.extend([np.mean(harmony), np.var(harmony)])
        perceptr = librosa.effects.percussive(y)
        features.extend([np.mean(perceptr), np.var(perceptr)])
        
        # 8. Tempo
        print(f"[INFO] Extracting tempo...")
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features.append(float(tempo))
        
        # 9. MFCCs (20 coefficients, mean and var for each)
        print(f"[INFO] Extracting MFCCs...")
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        for i in range(len(mfccs)):
            features.extend([np.mean(mfccs[i]), np.var(mfccs[i])])
        
        print(f"[INFO] Feature extraction completed. Extracted {len(features)} features.")
        return np.array(features, dtype=np.float32)
    
    except Exception as e:
        print(f"[ERROR] Feature extraction failed: {str(e)}")
        raise Exception(f"Error extracting features: {str(e)}")

@app.post("/predict_uploaded_audio")
async def predict_uploaded_audio(file: UploadFile = File(...)):
    """
    Predict genre from an uploaded audio file.
    Supports: .wav, .mp3, .ogg, .flac, .m4a, .aac, .wma
    """
    print(f"\n[INFO] ========== NEW UPLOAD REQUEST ==========")
    print(f"[INFO] Received file: {file.filename}")
    
    if model is None or scaler is None or label_encoder is None:
        print(f"[ERROR] Model not loaded!")
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    # Check file extension
    allowed_extensions = ['.wav', '.mp3', '.ogg', '.flac', '.m4a', '.aac', '.wma', '.aiff']
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    print(f"[INFO] File extension: {file_ext}")
    
    if file_ext not in allowed_extensions:
        print(f"[ERROR] Unsupported file format: {file_ext}")
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format. Allowed: {', '.join(allowed_extensions)}"
        )
    
    tmp_file_path = None
    # Save uploaded file temporarily
    try:
        print(f"[INFO] Saving uploaded file to temporary location...")
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name
        
        print(f"[INFO] File saved to: {tmp_file_path}")
        print(f"[INFO] File size: {os.path.getsize(tmp_file_path)} bytes")
        
        # Extract features from audio
        print(f"[INFO] Starting feature extraction...")
        features = extract_features_from_audio(tmp_file_path)
        print(f"[INFO] Feature extraction completed!")
        
        # Clean up temporary file
        os.unlink(tmp_file_path)
        print(f"[INFO] Temporary file deleted")
        
        # Validate feature count
        if len(features) != metadata['input_size']:
            print(f"[ERROR] Feature count mismatch: {len(features)} vs {metadata['input_size']}")
            raise HTTPException(
                status_code=500,
                detail=f"Feature extraction failed. Expected {metadata['input_size']} features, got {len(features)}"
            )
        
        # Save extracted features to JSON file
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        safe_filename = "".join(c for c in file.filename if c.isalnum() or c in (' ', '.', '_')).rstrip()
        feature_file = f"{UPLOAD_FEATURES_DIR}/{timestamp}_{safe_filename}.json"
        
        print(f"[INFO] Preprocessing features...")
        # Preprocess features
        features_scaled = scaler.transform(features.reshape(1, -1))
        
        # Convert to tensor and add sequence dimension
        features_tensor = torch.FloatTensor(features_scaled).unsqueeze(1).to(device)
        
        # Make prediction
        print(f"[INFO] Running model prediction...")
        with torch.no_grad():
            probabilities = model.predict(features_tensor)
            probs = probabilities.cpu().numpy()[0]
            predicted_idx = np.argmax(probs)
            predicted_genre = label_encoder.inverse_transform([predicted_idx])[0]
            confidence = float(probs[predicted_idx])
        
        print(f"[INFO] Prediction completed: {predicted_genre} ({confidence*100:.2f}%)")
        
        # Create probability dictionary
        all_probs = {
            genre: float(prob)
            for genre, prob in zip(metadata['genres'], probs)
        }
        
        # Save features and prediction results
        print(f"[INFO] Saving features to: {feature_file}")
        feature_data = {
            "filename": file.filename,
            "timestamp": timestamp,
            "features": features.tolist(),
            "predicted_genre": predicted_genre,
            "confidence": confidence,
            "all_probabilities": all_probs
        }
        
        with open(feature_file, 'w') as f:
            json.dump(feature_data, f, indent=2)
        
        print(f"[INFO] ========== REQUEST COMPLETED ==========\n")
        
        return {
            "filename": file.filename,
            "predicted_genre": predicted_genre,
            "confidence": confidence,
            "all_probabilities": all_probs,
            "feature_count": len(features),
            "features_saved_to": feature_file
        }
        
    except HTTPException:
        raise
    except Exception as e:
        # Clean up temporary file if it exists
        if tmp_file_path and os.path.exists(tmp_file_path):
            os.unlink(tmp_file_path)
        
        print(f"[ERROR] Processing failed: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error processing audio: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
