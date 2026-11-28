# Multi-modal Emotion-Cause Pair Extraction

This project extracts anger and anger-cause utterances from MELD/F.R.I.E.N.D.S. dialogues using text, audio, and video features. Each utterance receives binary predictions for **anger** and **cause**, and the model uses dialogue context to make those predictions.

## Approach

- **Data:** MELD dialogue clips were filtered to dialogues containing anger. Gemini was used to annotate the corresponding cause utterances, and the result is stored in `final.csv`.
- **Text:** BERT `bert-base-uncased` `[CLS]` embeddings (768 dimensions).
- **Audio:** YAMNet embeddings from 16 kHz audio (1024 dimensions).
- **Video:** Pre-trained Xception/Imagenet features sampled every 5 frames (2048 dimensions).
- **Model:** Three modality projection layers, feature fusion, and a transformer encoder produce separate anger and cause logits for every utterance.
- **Training:** AdamW, weighted binary cross-entropy, gradient clipping, learning-rate scheduling, and 90/10 dialogue-level train/validation splitting.

## Results

| Metric | Result |
|---|---:|
| Anger-Cause pair accuracy | 86.04% |
| Best dialogue-level F1 | 80.77% |

Training loss decreased from 0.9296 to 0.6561 over 20 epochs. The implementation reports additional utterance-level F1, precision, and recall metrics.

## Repository

- `feature_extractor.py` - extracts BERT, YAMNet, and Xception features.
- `test.py` - main custom transformer training, evaluation, checkpointing, and inference.
- `transformer.py` - standalone/dummy-data transformer implementation.
- `transformer_test.py` - Perceiver-based three-class experiment.
- `data_cleaning.py` - loads dialogue CSV rows and feature arrays.
- `combining_and_cleaning.ipynb` - path and dialogue filtering helpers.
- `final.csv` - dialogue text, labels, and media paths.
- `Friends_Clips/` - source audio/video clips.
- `features/` - extracted text, audio, and video `.npy` arrays.

## Setup

Use Python 3 and install the project dependencies:

```bash
python -m pip install pandas numpy torch scikit-learn transformers
python -m pip install tensorflow tensorflow-hub librosa opencv-python tqdm
```

Prepare the media paths in `final.csv` and ensure the generated feature files follow:

```text
features/text/text_feature_<Dialogue_ID>_<Utterance_ID>.npy
features/audio/audio_feature_<Dialogue_ID>_<Utterance_ID>.npy
features/video/video_feature_<Dialogue_ID>_<Utterance_ID>.npy
```

## Run

Extract features:

```bash
python feature_extractor.py
```

Update the CSV and feature paths in `test.py` if your local layout differs, then train:

```bash
python test.py
```

Training saves `best_model_epoch*.pt` and `final_model.pt` in `./models`. The script uses CUDA automatically when available and otherwise uses CPU.
