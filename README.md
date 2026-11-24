# Audio-Image-CNN: Environmental Sound Classification

A deep-learning project for environmental sound classification using audio-to-image transformation and convolutional neural networks. The project compares custom Simple CNN (SCNN) and Deep CNN (DCNN) architectures with pretrained ResNet50 and DenseNet121 models.

## Project overview

Raw audio recordings from the ESC-50 dataset are transformed into two-channel time-frequency representations. The channels contain a Log-Mel Spectrogram and its delta feature. These representations are resized and passed to CNN architectures for classification into five broader sound groups.

## Models implemented

### Simple CNN (SCNN)
- **SCNN 1:** Three-layer vanilla Simple CNN.
- **SCNN 2:** Simple CNN with padding.
- **SCNN 5:** Simple CNN with an increased number of filters.
- **SCNN 6:** Simple CNN with increased kernel size and padding.

### Deep CNN (DCNN)
- **DCNN 1:** Vanilla Deep CNN.
- **DCNN 2:** Deep CNN with padding of 1.
- **DCNN 3:** Deep CNN using uniform 3 × 3 kernels.

### Transfer learning
- **ResNet50:** ImageNet-pretrained ResNet50 adapted for two-channel spectrogram input and a five-class output. The notebook freezes the pretrained backbone initially and fine-tunes `layer4` and the classifier.
- **DenseNet121:** ImageNet-pretrained DenseNet121 adapted for two-channel spectrogram input and a five-class output. The notebook fine-tunes the final dense block, final normalization layer, and classifier.

## Dataset

This project uses the **ESC-50 (Environmental Sound Classification) dataset**, which contains 2,000 environmental audio recordings across 50 original sound classes.

The notebook groups the original ESC-50 target labels into five broader categories:

| Group | Original ESC-50 target IDs |
|---|---:|
| Animals | 0–9 |
| Natural sounds | 10–19 |
| Human sounds | 20–29 |
| Interior sounds | 30–39 |
| Exterior noises | 40–49 |

## Audio preprocessing pipeline

1. Load audio recordings using Librosa.
2. Generate a Log-Mel Spectrogram.
3. Calculate the delta feature from the Log-Mel Spectrogram.
4. Stack the Log-Mel and delta features as two channels.
5. Resize the resulting representation to **60 × 216**.
6. Convert the data into PyTorch tensors and load it using `DataLoader`.

The model input therefore has the shape **2 × 60 × 216** (channels × height × width).

## Training and evaluation

The notebook uses:
- PyTorch and Torchvision for model construction and training.
- Cross-entropy loss for classification.
- Adam/AdamW optimizers, depending on the model section.
- Learning-rate scheduling for the transfer-learning models.
- Accuracy and loss tracking across training and validation.
- Scikit-learn metrics for model evaluation.
- Matplotlib and Seaborn for plots and visualizations.

The notebook uses a stratified 85:15 split. **Evaluation note:** the current notebook assigns the validation loader to the test loader (`val_loader = test_loader`). Consequently, validation and test results are not independent in the current workflow. Treat reported test performance accordingly; for an unbiased final evaluation, create separate training, validation, and test splits.

