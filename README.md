# A Real-Time Deep Learning Framework for Predictive Maintenance in Smart Manufacturing Environments Using Autoencoder and ONNX Runtime

## Research Overview

This research develops a vibration-based condition monitoring framework using a healthy-trained autoencoder and ONNX Runtime. A QB60 centrifugal pump is used to investigate anomaly detection under different hydraulic operating conditions.

The framework integrates sensor acquisition, statistical feature extraction, deep learning inference and a configurable monitoring dashboard.

## Setup and Dashboard

**Offline replay.** Download or clone the repository and open `dashboard.html` in Chrome or Edge. Select a recorded example, then use Play or Show full run. No hardware or Python is required; replay uses stored ONNX scores rather than fresh browser inference.

**Live dashboard (Windows).** Open Command Prompt in the repository root. Install Python and the dependencies with `python -m pip install -r requirements.txt`.

Connect the ADXL345 to the ESP32: 3V3, GND, SDA to GPIO21 and SCL to GPIO22. In Arduino IDE, install the ESP32 board package, select the board and its COM port, and upload `adxl345_live_stream.ino`. Close Serial Monitor.

Find the ESP32 port under Ports (COM & LPT) in Device Manager. Run `python dashboard_server.py --data-dir . --port COM10 --baud 921600`, replacing COM10 with that port. Open `http://127.0.0.1:5050` in Chrome or Edge and select Start Live & record. Stop the server with Ctrl+C when finished.

Live ESP32–ONNX integration remains unverified. See [DASHBOARD_ACTIVATION.txt](DASHBOARD_ACTIVATION.txt) for the activation instructions and hardware verification notes.

## System Architecture

```mermaid
flowchart TD
    subgraph Acquisition
        A[QB60 Pump and ADXL345] --> B[ESP32]
    end

    subgraph Laptop Processing
        C[Python: 200 Samples to 9 Features]
        D[StandardScaler and ONNX Autoencoder]
        E[Rolling Median and Threshold]
        F[Monitoring Dashboard]
        C --> D --> E --> F
    end

    B -->|USB Serial: 921600 Baud| C

    subgraph Offline Training
        G[Healthy Training Sessions]
        H[Feature Extraction and Standardization]
        I[Autoencoder Training]
        J[Saved Scaler and Keras Model]
        K[ONNX Conversion]
        G --> H --> I --> J --> K
    end

    J --> D
    K --> D
```

The ESP32 performs vibration data acquisition, while the laptop handles preprocessing, inference and dashboard hosting.

ONNX inference has been verified offline. End-to-end real-time ESP32 and ONNX hardware integration remains unverified.

## Research Development Process

```mermaid
flowchart TD
    A[Develop QB60 Experimental Rig] --> B[Integrate ADXL345 and ESP32]
    B --> C[Collect Vibration Recordings]
    C --> D[Extract Statistical Features]
    D --> E[Partition Recording Sessions]
    E --> F[Fit Scaler and Train Autoencoder]
    F --> G[Calibrate Healthy Threshold]
    G --> H[Evaluate Restriction Conditions]
    H --> I[Adjust Threshold Empirically]
    I --> J[Convert Model to ONNX]
    J --> K[Perform Offline ONNX Verification]
    K --> L[Implement Monitoring Dashboard]
    L --> M[Live Hardware Validation Pending]
```

## Experimental Setup

The experimental platform consists of a QB60 centrifugal pump operating within a single-tank water recirculation system.

Three operating conditions were evaluated:

- Normal operation
- Mild discharge restriction
- Stronger discharge restriction

The restrictions represent controlled hydraulic operating changes rather than confirmed mechanical damage.

### Hardware and Software

| Component | Function |
|---|---|
| QB60 centrifugal pump | Experimental machinery |
| ADXL345 | Three-axis vibration measurement |
| ESP32 | Data acquisition |
| Python | Preprocessing and feature extraction |
| TensorFlow/Keras | Autoencoder training |
| StandardScaler | Feature standardization |
| ONNX Runtime | Model inference |
| Monitoring dashboard | Condition visualization |

## Feature Extraction

Each non-overlapping window contains 200 acceleration samples. Three statistical features are extracted from each measurement axis.

| Axis | Features |
|---|---|
| X | Mean, maximum, minimum |
| Y | Mean, maximum, minimum |
| Z | Mean, maximum, minimum |

Each window produces a nine-dimensional feature vector.

## Dataset Partition

| Recording Sessions | Purpose |
|---|---|
| Healthy 1–3 | Fit scaler and train autoencoder |
| Healthy 4 | Threshold calibration |
| Mild restriction | Exploratory evaluation |
| Stronger restriction | Exploratory evaluation |

Total healthy training windows: **1,472**.

## Autoencoder Architecture

```mermaid
flowchart LR
    A[Input: 9] --> B[Encoder: 6]
    B --> C[Latent Space: 3]
    C --> D[Decoder: 6]
    D --> E[Output: 9]
```

| Parameter | Configuration |
|---|---|
| Architecture | 9–6–3–6–9 |
| Hidden activation | ReLU |
| Output activation | Linear |
| Trainable parameters | 168 |
| Training data | Healthy feature vectors |
| Reconstruction loss | Mean Squared Error |

The autoencoder learns to reconstruct standardized features representative of healthy pump operation.

## Anomaly Detection

The anomaly score is calculated using the rolling median of the latest 30 reconstruction MSE values. The first 29 windows of each recording are excluded from classification during warmup.

A deviation is flagged when the rolling-median score exceeds the applied threshold.

| Threshold Version | Value | Determination |
|---|---:|---|
| V5 | 0.65317189 | 99th percentile of healthy calibration scores |
| V5.1 | 1.00 | Empirical threshold adjustment |

The revised threshold uses the existing trained model without retraining.

## Experimental Results

Retrospective results at threshold 1.00:

| Operating Condition | Flagged Windows | Flag Rate |
|---|---:|---:|
| Mild restriction | 0/461 | 0% |
| Stronger restriction | 461/461 | 100% |

The model identified sustained deviations during the stronger-restriction recording but failed to identify mild restriction at the selected threshold.

Training, calibration and threshold-development recordings are not independent test datasets. These results therefore represent exploratory condition-monitoring performance rather than validated fault-detection accuracy.

## Implementation Status

| Component | Status |
|---|---|
| Vibration acquisition | Implemented |
| Feature extraction | Implemented |
| Healthy-only autoencoder training | Completed |
| Threshold calibration | Completed |
| ONNX model conversion | Completed |
| Offline ONNX inference verification | Completed |
| Monitoring dashboard | Implemented |
| Live ESP32–ONNX integration verification | Pending |
| Independent cross-day validation | Pending |

## Limitations and Future Research

- Limited sensitivity to mild operating-condition deviations.
- Evaluation focused on a single centrifugal pump.
- Controlled hydraulic restrictions do not establish mechanical fault diagnosis.
- Independent validation across different operating conditions remains necessary.
- Live ESP32–ONNX hardware verification remains pending.

The framework is intended for machine condition monitoring rather than predicting exact equipment failure times.

## Researcher

**Ryan Isaiah Harry**

Faculty of Electrical Engineering  
Universiti Teknologi MARA  
Cawangan Johor, Kampus Pasir Gudang, Johor, Malaysia

**Research Supervisor:** Zakariah Bin Yusuf
