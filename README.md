# Musical Instrument Classification with CRNN

> [Ler em Português](README.pt-BR.md)

This project explores musical instrument classification from audio signals using a hybrid Convolutional Recurrent Neural Network (CRNN). The goal is to identify the instrument present in an audio sample among four classes: drums, guitar, piano, and violin.

The project was developed as part of the Artificial Neural Networks course at Senac Sao Paulo and focuses on understanding how the sound pattern, timbre, harmonic content, and temporal evolution of each instrument can be transformed into features that a neural network can learn.

## Project Motivation

In a music production context, manually sorting audio samples by instrument can be slow and dependent on specialist evaluation. This project proposes an AI-based pipeline to reduce that effort by automatically classifying audio samples according to their instrument family.

## Main Idea

Instead of feeding raw audio directly into the model, the audio signal is transformed into a visual and temporal representation. Each audio segment is converted into feature maps that behave similarly to image channels:

- Mel Spectrogram: captures frequency information aligned with human hearing.
- MFCC: represents timbre and spectral texture.
- Chroma STFT: captures harmonic and pitch-related information.

These features are normalized and combined into a tensor used by the CRNN model.

## Dataset

The project uses the Musical Instruments Sound Dataset from Kaggle:

https://www.kaggle.com/datasets/soumendraprasad/musical-instruments-sound-dataset

Classes used:

- Sound_Drum
- Sound_Guitar
- Sound_Piano
- Sound_Violin

During the data audit, inconsistencies were found in the original metadata, including drum sounds incorrectly labeled as violin. The notebook includes a dataset cleaning step to correct these labels before training.

## Methodology

The pipeline follows these main steps:

1. Load and audit the dataset metadata.
2. Correct inconsistent labels.
3. Normalize audio volume.
4. Trim silence from audio boundaries.
5. Split audio into 3-second segments.
6. Apply data augmentation to training samples.
7. Extract MFCC and Chroma features.
8. Normalize features independently.
9. Convert features into fixed-size tensors.
10. Train and evaluate a CRNN model.

The 3-second window was chosen because it provides enough temporal context to capture the attack, sustain, decay, and release behavior of musical instruments while keeping the input size computationally manageable.

## Model Architecture

The final model uses a CRNN architecture:

- CNN blocks extract spatial patterns from the feature representation.
- GRU layers learn the temporal evolution of the sound.
- ELU activations help the model handle normalized audio features.
- Dropout and L2 regularization reduce overfitting.
- Softmax output predicts one of the four instrument classes.

A simpler CNN baseline was also tested. The CRNN approach performed better because it considers not only what the audio looks like in the frequency domain, but also how the sound changes over time.

## Results

The project documentation reports a final CRNN accuracy of approximately 87%. The current saved notebook output shows 83% accuracy on the test set, with strong performance especially for violin classification.

Current notebook classification report:

- Sound_Drum: F1-score 0.78
- Sound_Guitar: F1-score 0.78
- Sound_Piano: F1-score 0.81
- Sound_Violin: F1-score 0.95
- Overall accuracy: 0.83

This difference may be caused by random audio segment selection, augmentation randomness, cached tensors, or a different training run.

## Trained Model

The repository includes `model.keras`, the final trained Keras model generated from the CRNN pipeline.

This file can be used for inference without retraining the network, as long as new audio samples go through the same preprocessing steps used in the notebook: audio loading, silence trimming, 3-second segmentation, feature extraction, normalization, and tensor shaping.

## How to Run

The notebook was designed to run on Google Colab.

Recommended setup:

1. Open `Redes_Neurais_Audio.ipynb` or `Redes_Neurais_Áudio.ipynb` in Google Colab.
2. Enable GPU acceleration: `Runtime > Change runtime type > T4 GPU`.
3. Download the Kaggle dataset.
4. Upload the dataset to Google Drive.
5. Organize the files as follows:

```text
Google Drive/
└── Atividade Audio/
    ├── Metadata_Train.csv
    ├── Metadata_Test.csv
    ├── Train/
    └── Test/
```

6. Run all cells in order.

## Technologies

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab

## Key Learnings

This project showed that data quality is as important as model architecture. Cleaning wrong labels, balancing classes, trimming silence, and transforming audio into meaningful features had a direct impact on model performance.

The most important technical insight was that instrument classification depends not only on frequency content, but also on temporal behavior. A guitar, piano, violin, and drum may share frequency regions, but their sound evolves differently across time.
