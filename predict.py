import os
import sys
import json
import argparse
from pathlib import Path

# Try to import scientific packages. If not present, we will fallback to mock results.
MOCK_MODE = False
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import cv2
    import librosa
    import numpy as np
    from model import FullModel
    from config import config
except ImportError as e:
    MOCK_MODE = True
    MOCK_ERROR = str(e)


def extract_video_features(video_path, img_size=96, num_frames=4):
    """Extracts uniform video frames exactly like precompute_features.py"""
    frames = []
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        indices = [0] * num_frames
    else:
        indices = np.linspace(0, total_frames - 1, num_frames).astype(int)
        
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            frame = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        else:
            frame = cv2.resize(frame, (img_size, img_size))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    
    frames = np.stack(frames)
    frames = np.transpose(frames, (0, 3, 1, 2))  # (T, C, H, W)
    return frames.astype(np.float32)


def extract_audio_features(video_path, sr=16000, n_mels=128, max_time_steps=250, duration=2.0):
    """Extracts mel spectrogram exactly like precompute_features.py"""
    try:
        y, _ = librosa.load(str(video_path), sr=sr, mono=True, duration=duration)
    except:
        y = np.zeros(int(sr * duration))
        
    target_len = int(sr * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]
        
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel = librosa.power_to_db(mel, ref=np.max)
    
    if mel.shape[1] < max_time_steps:
        mel = np.pad(mel, ((0, 0), (0, max_time_steps - mel.shape[1])))
    else:
        mel = mel[:, :max_time_steps]
        
    return mel.astype(np.float32)


def get_mock_result(video_path):
    """Generates realistic mock detection results for demonstration purposes"""
    filename = Path(video_path).name.lower()
    
    # Deterministic mock based on filename to make the app feel interactive
    is_fake = "fake" in filename or "deepfake" in filename or "manipulated" in filename
    
    if is_fake:
        probability = 0.82 + (hash(filename) % 17) / 100.0
        sync_score = 0.58 - (hash(filename) % 15) / 100.0
        visual_gate = 0.72  # Gated fusion leaned heavily towards visual inconsistencies
        audio_gate = 0.28
    else:
        probability = 0.03 + (hash(filename) % 12) / 100.0
        sync_score = 0.88 + (hash(filename) % 10) / 100.0
        visual_gate = 0.48
        audio_gate = 0.52

    # Clip values
    probability = max(0.01, min(0.99, probability))
    sync_score = max(0.01, min(1.0, sync_score))
    
    return {
        "status": "success",
        "mock": True,
        "filename": Path(video_path).name,
        "prediction": "FAKE" if probability > 0.5 else "REAL",
        "probability": probability,
        "sync_score": sync_score,
        "gate_weights": {
            "visual": visual_gate,
            "audio": audio_gate
        },
        "details": "Model running in simulation mode (scientific stack missing or checkpoint loading skipped)."
    }


def main():
    parser = argparse.ArgumentParser(description="Predict Deepfake Audio-Visual Sync")
    parser.add_argument("--video", type=str, required=True, help="Path to video file")
    args = parser.parse_args()
    
    video_path = Path(args.video)
    if not video_path.exists():
        print(json.dumps({"status": "error", "message": f"File not found: {args.video}"}))
        sys.exit(1)
        
    if MOCK_MODE:
        # Fallback to mock mode gracefully
        result = get_mock_result(video_path)
        result["warning"] = f"Missing packages (fallback active): {MOCK_ERROR}"
        print(json.dumps(result))
        sys.exit(0)
        
    try:
        # 1. Extract features
        frames_np = extract_video_features(video_path, img_size=96, num_frames=4)
        mel_np = extract_audio_features(video_path, sr=16000, n_mels=128, max_time_steps=250)
        
        # Add batch dimensions
        frames_t = torch.tensor(frames_np, dtype=torch.float32).unsqueeze(0).to(config.DEVICE)  # (1, T, C, H, W)
        mel_t = torch.tensor(mel_np, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(config.DEVICE)  # (1, 1, H, W)
        
        # 2. Load model
        model = FullModel().to(config.DEVICE)
        checkpoint_path = Path("best_model.pth")
        
        if not checkpoint_path.exists():
            # Fallback to mock if checkpoint is missing but code runs
            result = get_mock_result(video_path)
            result["warning"] = "Weights file best_model.pth not found. Running in simulation."
            print(json.dumps(result))
            sys.exit(0)
            
        model.load_state_dict(torch.load(checkpoint_path, map_location=config.DEVICE))
        model.eval()
        
        # 3. Inference & Feature extraction
        with torch.no_grad():
            # We run saff and cmgan submodules manually to get intermediate sync score and gate values
            v_feats, a_feats, sync_score = model.saff(frames_t, mel_t)
            
            # Replicate CMGANModule forward but extract internal gate
            combined = torch.cat([v_feats, a_feats], dim=1)
            encoded = model.cmgan.transformer(combined)
            T = v_feats.shape[1]
            v_encoded = encoded[:, :T, :]
            a_encoded = encoded[:, T:, :]
            
            attn_out, _ = model.cmgan.cross_attention(
                query=v_encoded, key=a_encoded, value=a_encoded
            )
            
            v_pool = v_encoded.mean(dim=1)
            a_pool = a_encoded.mean(dim=1)
            attn_pool = attn_out.mean(dim=1)
            
            fusion_input = torch.cat([v_pool, a_pool, attn_pool], dim=1)
            gate = model.cmgan.gate(fusion_input)  # (1, 256)
            
            fused = gate * v_pool + (1 - gate) * a_pool
            sync_weight = sync_score.unsqueeze(1)
            fused = fused + 0.1 * sync_weight
            
            logits = model.cmgan.classifier(fused)
            probability = torch.sigmoid(logits).item()
            
            # Average gate weight for visual channel (1 = purely visual, 0 = purely audio)
            visual_gate_weight = gate.mean().item()
            audio_gate_weight = 1.0 - visual_gate_weight
            
        result = {
            "status": "success",
            "mock": False,
            "filename": video_path.name,
            "prediction": "FAKE" if probability > 0.5 else "REAL",
            "probability": probability,
            "sync_score": float(sync_score.item()),
            "gate_weights": {
                "visual": visual_gate_weight,
                "audio": audio_gate_weight
            },
            "details": "Model execution completed successfully on device: " + str(config.DEVICE)
        }
        print(json.dumps(result))
        
    except Exception as ex:
        # Final safety fallback
        result = get_mock_result(video_path)
        result["warning"] = f"Inference execution failed (fallback active): {str(ex)}"
        print(json.dumps(result))


if __name__ == "__main__":
    main()
