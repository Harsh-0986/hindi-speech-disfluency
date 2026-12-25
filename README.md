# Hindi speech disfluency restoration

Speech recognition usually drops fillers such as उम्म and हम्म. This puts them back into a clean Hindi transcript by listening to the audio, without changing any of the original words. Built for a college deep learning competition on Kaggle.

**Result: mean word error rate of 0.158 on validation, down from 0.345 for the model's raw output.**

| Output | Mean WER (validation) |
|---|---|
| Model output alone | 0.345 |
| Clean transcript, unchanged | 0.208 |
| Clean transcript with fillers merged in | **0.158** |

Validation is 180 clips held out from 900. The merge settings were picked on that same split, so expect a slightly higher error on unseen data.

## How it works

1. Whisper-medium is fine-tuned on the audio, starting from [`vasista22/whisper-hindi-medium`](https://huggingface.co/vasista22/whisper-hindi-medium). The clean transcript is given to the decoder as a prompt, so the model learns to add what is missing.
2. The output is aligned with the clean transcript, and only the fillers are copied over. The clean words are never touched.
3. When the clean transcript is empty, the fillers heard in the audio are used on their own.

## Files

- [`train.ipynb`](train.ipynb): preparation, training, validation and error analysis (Colab, T4 GPU)
- [`inference.ipynb`](inference.ipynb): loads the trained model and writes the predictions (Kaggle, T4 GPU)
- Trained model: [harsh2102/Automatic-Disfluency-Restoration](https://huggingface.co/harsh2102/Automatic-Disfluency-Restoration) on Hugging Face

The data belongs to the `disfluency-restoration` Kaggle competition and is not included. The notebooks download it with `kagglehub`, which needs a Kaggle account that has joined the competition.
