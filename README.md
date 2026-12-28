# Speech Emotion Recognition

[**Try the demo**](https://speech-emotion-recognition-pytorch.onrender.com) · [Run locally](#run-locally) · [Architecture](docs/architecture.md) · [Test results](results/final_test_results.json)

Record or upload a speech clip and compare scores for eight vocal expressions. The Gradio app runs a **PyTorch** model exported to ONNX. Switching to **ONNX Runtime** [reduced local process memory by 43.3%](#why-onnx-runtime) after one prediction.

**Try saying the same sentence twice.** Record “I just found the keys” once calmly and once with surprise. Select **Analyze Emotion** after each take. Which scores change when you keep the words the same?

Use 3–10 seconds of clear speech. The app accepts up to 30 seconds and 25 MiB per clip. The hosted demo may take a minute to wake up after inactivity.

## Run locally

The [trained model and scaler](models/) are included. With Git and Python 3.12 installed, run the following in a macOS or Linux terminal.

```bash
git clone https://github.com/lil8trap/speech-emotion-recognition.git
cd speech-emotion-recognition
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-render.txt
python app.py
```

Open <http://127.0.0.1:7860>. To restart later, activate the virtual environment in the folder containing `app.py` and run `python app.py`.

## How a clip becomes a prediction

1. [Gradio](app.py) checks the file size and duration. [Librosa](src/features.py) loads the audio as mono at 22,050 Hz.
2. The feature extractor computes 40 mel-frequency cepstral coefficients (MFCCs) per frame. The mean and standard deviation of each coefficient give **80 features** for a clip of any accepted length.
3. The [ONNX predictor](src/predict_onnx.py) standardizes each feature using the training set's mean and scale. The [7,528-parameter network](src/model.py) has two hidden layers with 64 and 32 units, each followed by ReLU.
4. Softmax converts the eight outputs into scores. The app highlights the highest score and shows all eight labels — neutral, calm, happy, sad, angry, fearful, disgust, and surprised.

## Evaluation on unseen speakers

The [data preparation script](src/prepare_data.py) splits RAVDESS by actor so that no test speaker appears in training or validation. Actors 01–16 form the training set, 17–20 the validation set, and 21–24 the test set.

| Test set | Correct predictions | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| 4 actors, 240 clips | 95 | **39.58%** | **0.373** |

[Saved results](results/final_test_results.json) are for the class-weighted PyTorch model at epoch 91. Macro F1 gives each expression equal weight.

RAVDESS contains acted speech. The model always picks one of the eight labels, even for background noise. A high score cannot establish how the speaker feels.

## Why ONNX Runtime

The original PyTorch service hit memory limits on Render. The app now reuses a single ONNX Runtime CPU session and keeps PyTorch out of the web process. In a local macOS comparison, this saved **138.4 MB after one prediction**.

| When measured | PyTorch | ONNX Runtime | Reduction |
| --- | ---: | ---: | ---: |
| After model load | 205.5 MB | 52.2 MB | 74.6% |
| After one prediction | 319.5 MB | 181.1 MB | 43.3% |

These are snapshots of process memory on macOS. Peak memory and usage on Render's Linux instances may differ.

Render installs `requirements-render.txt` and starts `python app.py`. The server reads `PORT` (default `7860`). Set `ENABLE_WARMUP=1` to run a prediction at startup.

## Verify the model

With just the app dependencies installed, run the [ONNX test](tests/test_onnx.py). It generates a temporary WAV, runs the exported model, and checks that the eight scores sum to one and agree with the predicted label.

```bash
python -m unittest discover -s tests -p 'test_onnx.py' -v
```

For the full suite and the [PyTorch–ONNX comparison](compare_onnx.py), install the development dependencies in the same environment.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python compare_onnx.py
```

The comparison checks raw model outputs (logits) on ten reproducible feature vectors. Both runtimes chose the same class for all ten. This measures how faithfully the export preserves the PyTorch model's behaviour.

## Evaluate or retrain on RAVDESS

Download `Audio_Speech_Actors_01-24.zip` from [RAVDESS on Zenodo](https://zenodo.org/records/1188976) by Steven R. Livingstone and Frank A. Russo. Extract the actor folders under `data/ravdess/Audio_Speech_Actors_01-24/`. Two tests skip automatically if the sample in `Actor_01/` is missing.

To evaluate the bundled checkpoint, run these commands with the development dependencies installed.

```bash
python -m src.prepare_data
python -m src.evaluate --split test --checkpoint models/emotion_nn_80_weighted_checkpoint.pt
```

To train a new model on the prepared features, run `python -m src.train` followed by `python -m src.evaluate --split test`. [Training](src/train.py) writes `models/emotion_nn_reproduced.pt` and leaves the demo's exported model unchanged.

---

Built by [lil8trap](https://github.com/lil8trap).
