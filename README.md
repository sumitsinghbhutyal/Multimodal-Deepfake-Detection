<<<<<<< HEAD
# Multi-Modal Audio-Visual Deepfake Detection (LAV-DF)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Latest-green.svg)](https://opencv.org/)
[![Librosa](https://img.shields.io/badge/Librosa-Latest-red.svg)](https://librosa.org/)

This repository implements a state-of-the-art **Multi-Modal Deepfake Detection System** designed to identify manipulated digital media (deepfakes). Trained on the **LAV-DF (Lip-Sync Audio-Video DeepFake)** dataset, this system analyzes synchronized audio-visual cues to detect subtle mismatches between the facial movements (lips) and spoken speech. 

Unlike single-modality detectors that examine only video artifacts (e.g., face warping) or only audio anomalies (e.g., synthetic speech signatures), this project integrates both channels. It leverages cross-modal attention and alignment to detect sophisticated deepfakes where one or both channels have been manipulated or synthesized.

---

## 🌟 Key Features

*   **Multi-Modal Architecture**: Joint learning from video frames and audio mel-spectrograms.
*   **SAFF (Sync-Aware Feature Fusion)**: Computes audio-visual synchronization alignment scores using cosine similarity between temporal visual and audio features.
*   **CM-GAN (Cross-Modal Gated Attention Network)**: Captures inter-modality dependencies through a Transformer Encoder and Multi-head Cross-Attention, combined with a Sigmoid-gated fusion layer.
*   **Feature Precomputation**: Efficient feature caching pipeline that extracts and stores uniform video frames and log-mel spectrograms as compressed `.npz` archives to accelerate training.
*   **Flexible Training Scripts**: Independent training pipelines for the SAFF-Only, CM-GAN-Only, and Combined Full models.
*   **Interactive Demo Notebook**: A complete Colab-compatible walkthrough demonstrating video/audio parsing, feature visualization, and classification outputs.

---

## 📐 Backend System Architecture

The pipeline consists of four major stages: **Preprocessing & Caching**, **Feature Encoding**, **Gated Fusion & Sync Weighting**, and **Binary Classification**. 

```mermaid
graph TD
    %% Input Sources
    subgraph Input ["Input Data"]
        V[Raw Video File]
    end

    %% Preprocessing Pipeline
    subgraph Prep ["Preprocessing & Feature Cache"]
        V -->|Uniform Sampling| FE[Frame Extractor: 4 Frames]
        V -->|Audio Demux & Resample| AE[Audio Extractor: 2s, 16kHz]
        FE -->|Resize 96x96| IM[Normalized Image Tensors]
        AE -->|Librosa| MS[Log-Mel Spectrogram]
        IM -->|savez_compressed| FC[Cached Frames npz]
        MS -->|savez_compressed| MC[Cached Mels npz]
    end

    %% Model Backbone Pipeline
    subgraph SAFF_Backbone ["SAFF Feature Extraction Module"]
        FC -->|Load Tensor| EB0["EfficientNet-B0 Backbone"]
        EB0 -->|Adaptive AvgPool| VP[Visual Pooled Features]
        VP -->|Linear Projection| V_feats["Visual Temporal Embeddings (B, T, 256)"]

        MC -->|Load Tensor| ACNN["2D Convolutional Net"]
        ACNN -->|Mean Pool Frequency| AP[Audio Pooled Features]
        AP -->|Temporal Alignment| A_feats["Audio Temporal Embeddings (B, T, 256)"]

        V_feats & A_feats -->|Cosine Similarity| Sync["Audio-Visual Sync Score (B, )"]
    end

    %% Fusion Pipeline
    subgraph CMGAN_Fusion ["CM-GAN Gated Fusion Module"]
        V_feats & A_feats -->|"Concatenate (B, 2T, 256)"| TE["Transformer Encoder (1 Layer, 4 Heads)"]
        TE -->|Split| V_enc["Visual Encoded (B, T, 256)"]
        TE -->|Split| A_enc["Audio Encoded (B, T, 256)"]
        
        V_enc -->|Query| CA["Cross-Attention Layer"]
        A_enc -->|Key & Value| CA
        
        V_enc -->|Temporal Mean| V_mean["Visual Vector (B, 256)"]
        A_enc -->|Temporal Mean| A_mean["Audio Vector (B, 256)"]
        CA -->|Temporal Mean| CA_mean["Cross-Attn Vector (B, 256)"]
        
        V_mean & A_mean & CA_mean -->|Concatenate| F_in["Fusion Input (B, 768)"]
        F_in -->|Linear + Sigmoid| Gate["Gated Weight (B, 256)"]
        
        Gate & V_mean & A_mean -->|"Gate * V + (1-Gate) * A"| GF["Gated Fusion Feature (B, 256)"]
        GF & Sync -->|"GF + 0.1 * Sync"| Combined["Final Feature Vector (B, 256)"]
    end

    %% Classification
    subgraph Output_Classifier ["MLP Classifier & Output"]
        Combined -->|"Linear + ReLU + Dropout"| MLP["Multi-Layer Perceptron"]
        MLP -->|Sigmoid| Pred["Deepfake Probability (REAL / FAKE)"]
    end

    classDef input fill:#f9f,stroke:#333,stroke-width:2px;
    classDef prep fill:#bbf,stroke:#333,stroke-width:1px;
    classDef model fill:#dfd,stroke:#333,stroke-width:1px;
    classDef output fill:#fdd,stroke:#333,stroke-width:2px;
    
    class V input;
    class FC,MC prep;
    class Pred output;
```

### 1. Preprocessing & Caching
Raw videos are decomposed into spatial and temporal components:
*   **Video**: 4 frames are sampled uniformly, resized to 96x96, normalized, and transposed to `(T, C, H, W)`.
*   **Audio**: The first 2 seconds of audio are extracted and resampled to 16 kHz. A log-mel spectrogram is computed with 128 mel frequency bins and 250 time steps.
*   These representations are stored locally to prevent redundant compute during model iteration.

### 2. Feature Encoding
*   **Visual Branch**: An `EfficientNet-B0` architecture extracts representations from the 4 frames. They are pooled and projected into a temporal visual feature sequence of size `(B, T, 256)`.
*   **Audio Branch**: A 2-D Convolutional Network encodes the Mel Spectrogram. It performs average pooling across the frequency bins to compress spatial dimension while retaining temporal context `(B, time, 64)`. The time sequence is downsampled or padded to match the video frame length `T` and projected to `(B, T, 256)`.

### 3. Gated Fusion & Sync Weighting
*   **SAFF Core**: Calculates the frame-wise cosine similarity between visual embedding $V_t$ and audio embedding $A_t$ for all time steps $t \in [1, T]$, generating an overall audio-visual synchronization score.
*   **CM-GAN Core**: Concatenates the temporal sequences of both domains and processes them via a Transformer Encoder to learn shared context. A Multi-head Cross-Attention block processes visual tokens as the Query and audio tokens as Key/Value to weight speech-associated lip movements. 
*   **Gate Module**: A Sigmoid-gated feedforward network learns a feature-wise weighting factor from the pooled visual, audio, and attention representations. It dynamically controls the contribution of each modality:
    $$\text{Fused} = \text{Gate} \odot V_{\text{pool}} + (1 - \text{Gate}) \odot A_{\text{pool}}$$
*   Finally, the scaled SAFF synchronization score is added to the fused feature vector to inject physical alignment info.

### 4. Classification
The combined feature vector is passed to a Multi-Layer Perceptron (MLP) classifier with dropout regularizations. It outputs a single scalar logit, which is mapped via a Sigmoid function to output the probability of the video being a **FAKE**.

---

## 📂 Repository File Structure

Each file in the project has a specific role:

*   **[`config.py`](file:///d:/projects/miniproj/config.py)**: Central configuration manager. Defines path settings (dataset directories, precomputed feature cache locations), model hyperparameters (number of frames, image dimensions, audio sample rate, mel bins), and hardware details (CUDA/CPU device choice, batch size, and worker threads).
*   **[`precompute_features.py`](file:///d:/projects/miniproj/precompute_features.py)**: A standalone pipeline script that processes raw video dataset records. It extracts uniform video frames and log-mel spectrograms, applies padding/truncation, and saves them as compressed `.npz` arrays to the caching directory defined in the config.
*   **[`dataset.py`](file:///d:/projects/miniproj/dataset.py)**: Custom PyTorch dataset implementation (`LAVDFDataset`). Loads metadata records (`metadata.json` or `metadata.min.json`), computes binary labels based on audio/video modifications, splits indices into train/dev/test datasets, and loads cached `.npz` features on-the-fly.
*   **[`model.py`](file:///d:/projects/miniproj/model.py)**: Implements the **FullModel** combining SAFF and CM-GAN. Houses the `SAFFModule` (feature encoders + sync score logic) and the `CMGANModule` (transformer + cross-attention + gated fusion + MLP classifier).
*   **[`model_saff.py`](file:///d:/projects/miniproj/model_saff.py)**: Implements `SAFFOnlyModel` which encodes video and audio inputs, computes the cosine similarity sync score, and maps a simple concatenated vector `[v_pool, a_pool, sync_score]` to the MLP classifier without Transformer/Cross-Attention blocks.
*   **[`model_cmgan.py`](file:///d:/projects/miniproj/model_cmgan.py)**: Implements `CMGANOnlyModel` which runs the complete multi-head cross-attention and gated fusion pipeline, but excludes the SAFF sync score adjustment from the classifier.
*   **[`train.py`](file:///d:/projects/miniproj/train.py)**: The training driver script for the combined `FullModel`. Coordinates the training loops, validation cycles, mixed-precision scaling (`torch.amp`), performance monitoring (Accuracy, F1, and AUC), and weights serialization (`best_model.pth`).
*   **[`train_saff.py`](file:///d:/projects/miniproj/train_saff.py)**: Dedicated training driver for `SAFFOnlyModel`. Saves the weights to `best_saff_model.pth`.
*   **[`train_cmgan.py`](file:///d:/projects/miniproj/train_cmgan.py)**: Dedicated training driver for `CMGANOnlyModel`. Saves the weights to `best_cmgan_model.pth`.
*   **[`deepfake_demo.ipynb`](file:///d:/projects/miniproj/deepfake_demo.ipynb)**: An interactive Jupyter Notebook/Google Colab demo. Simulates the inference pipeline step-by-step with visualizations (frame extraction grid, audio waveform, mel-spectrogram, sync score plot, and classification verdict).

---

## ⚙️ Setup and Installation

### 1. Clone & Initialize Environment
Clone the repository and initialize the project directory:
```bash
git clone https://github.com/yellowflickerbeat/deepfake_detection_sem6.git
cd deepfake_detection_sem6
```

### 2. Install Dependencies
Install the required packages. You can use pip:
```bash
pip install torch torchvision torchaudio opencv-python librosa soundfile scikit-learn tqdm pandas numpy matplotlib moviepy ffmpeg-python
```

### 3. Dataset Configuration
Ensure you have the **LAV-DF** dataset downloaded. Update the paths in `config.py` to match your local setup:
```python
# In config.py
DATA_ROOT = Path("path/to/your/LAV-DF/dataset")
CACHE_ROOT = Path("path/to/save/cached_features")
```

---

## 🚀 Execution Guide

### 1. Precompute Features (Required before training)
Run the feature extraction precomputation script to generate cached `.npz` arrays. This is essential to prevent CPU bottlenecking during training:
```bash
python precompute_features.py
```

### 2. Model Training
You can train any of the three models depending on your experimental setup:

*   **Train the Full Combined Model (Recommended)**:
    ```bash
    python train.py
    ```
*   **Train the SAFF-Only Baseline**:
    ```bash
    python train_saff.py
    ```
*   **Train the CMGAN-Only Baseline**:
    ```bash
    python train_cmgan.py
    ```

Training will log loss, accuracy, F1-score, and AUC metrics at each epoch for both training and validation splits. The best performing model checkpoint (based on the average of Validation F1 and AUC) is automatically saved.

### 3. Run Interactive Demo
Launch the Jupyter Notebook to run a step-by-step verification on individual video samples:
```bash
jupyter notebook deepfake_demo.ipynb
```
The notebook is fully configured for Google Colab, allowing you to upload local video samples, visualize the intermediate audio spectrograms, and run simulated predictions.

---

## 📊 Hyperparameters and Configuration

Below are the default settings configured in `config.py`:

| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| `BATCH_SIZE` | `8` | Size of training mini-batches |
| `LR` | `1e-4` | Learning rate for AdamW Optimizer |
| `EPOCHS` | `5` | Total number of training epochs |
| `NUM_FRAMES` | `4` | Number of video frames uniformly sampled per video |
| `IMG_SIZE` | `112` | Video frame height and width dimension for input |
| `AUDIO_DURATION`| `2.0` | Target length of audio clips extracted (in seconds) |
| `AUDIO_SR` | `16000` | Sample rate for librosa audio resampling (16 kHz) |
| `N_MELS` | `128` | Number of Mel filter bands |
| `MAX_AUDIO_TIME_STEPS` | `400` | Maximum length of Mel Spectrogram time dimension |

---

> [!NOTE]
> Training requires a GPU with CUDA support for mixed-precision (`autocast`) optimization. If no GPU is available, the code will automatically fall back to CPU execution.

> [!TIP]
> Precomputing features using `precompute_features.py` requires substantial disk space on your cache drive due to compressed `.npz` file storage for frames and mel features. Ensure your target drive has adequate capacity.
=======
# Mulitmodal-Deepfake-Detection
>>>>>>> 646704fe475f0fd6f884e9a6029eef078195c10c
