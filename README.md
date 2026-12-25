# Hindi speech disfluency restoration

Speech recognition usually drops fillers such as उम्म and हम्म. This puts them back into a clean Hindi transcript by listening to the audio, without changing any of the original words. Built for a college deep learning competition on Kaggle.

**Result: mean word error rate (WER) of 0.158 on validation, down from 0.208 for the clean transcript and 0.345 for the model's raw output.** Lower is better.

## The data

| | |
|---|---|
| Labelled clips | 900, with audio and a full transcript including fillers |
| Test clips | 100, with audio and a clean transcript |
| Clip length | mean 9.7 seconds, from 1 to 15 seconds |
| Fillers | a list of 29, each one to four words long |
| Split | 720 training, 180 validation, seed 42 |

The labelled clips only come with the full transcript. The clean version is made by removing every listed filler, matching the longest phrase first.

## How it works

1. **Listen.** A fine-tuned Whisper-medium transcribes the audio. The clean transcript is given to the decoder as a prompt, so the model knows the words and learns to add what is missing.
2. **Align.** The output is lined up with the clean transcript using Python's `difflib.SequenceMatcher`.
3. **Merge.** Only the fillers are copied across, into the matching gaps, with a limit on how many go in each gap. The clean words are never touched, so recognition mistakes in them do not reach the result.
4. **Handle empty transcripts.** When a clip is nothing but fillers, the ones heard in the audio are used on their own. If none are heard, the answer falls back to हम्म.

## Training settings

| | |
|---|---|
| Starting model | [`vasista22/whisper-hindi-medium`](https://huggingface.co/vasista22/whisper-hindi-medium), all weights trained |
| Length | 5 epochs, 225 steps, 34 minutes on a T4 GPU |
| Learning rate | 1e-5, with 50 warm-up steps |
| Batch | 2 clips, accumulated over 8 steps |
| Optimiser | Adafactor, 16-bit precision, gradient checkpointing |
| Prompt | up to 223 tokens, left out for 15% of samples |
| Decoding | beam search, 4 beams |

The prompt tokens do not count towards the loss. Training loss fell from 3.44 at step 25 to 0.35 at step 225.

## Results

| Output | Corpus WER | Mean WER per clip |
|---|---|---|
| Model output alone | 0.140 | 0.345 |
| Clean transcript, unchanged | 0.074 | 0.208 |
| Merged, up to 1 filler per gap | 0.060 | 0.161 |
| Merged, up to 2 | 0.057 | 0.168 |
| Merged, up to 3 | 0.056 | 0.171 |
| Merged, up to 5 | 0.056 | 0.168 |
| **Final: 1 per gap, 2 when the transcript is empty** | | **0.158** |

Corpus WER counts errors over all words together. Mean WER averages the score of each clip, so short clips weigh more.

### Where the errors are

The notebook measured these before the final settings were chosen, so they describe the merged output and not the exact final version.

- **Clips with an empty clean transcript** are the hardest (up to 1 filler per gap): 17 of the 180 validation clips, with a mean WER of 0.714. The other 163 average 0.103.
- **Missed fillers** (up to 5 per gap): 141 in total, most often हम्म, ह and उम्म.
- **Extra fillers** (up to 5 per gap): 112 in total, most often हम्म, अह and हां.

## Limits

- The merge settings were picked on the same 180 clips the scores are reported on. Expect a slightly higher error on unseen data.
- Only the 29 listed fillers can be restored. Repeated words and false starts are not handled.
- The settings file published with the model comes from a slightly different run. It allows up to 10 fillers for an empty transcript instead of 2, and records a mean WER of 0.165 for the one-per-gap merge. Running the published model may not give exactly 0.158.

## Files

- [`train.ipynb`](train.ipynb): preparation, training, validation and error analysis (Colab, T4 GPU)
- [`inference.ipynb`](inference.ipynb): loads the trained model and writes the predictions (Kaggle, T4 GPU)
- Trained model: [harsh2102/Automatic-Disfluency-Restoration](https://huggingface.co/harsh2102/Automatic-Disfluency-Restoration) on Hugging Face

## Running it

The data belongs to the `disfluency-restoration` Kaggle competition and is not included. The notebooks download it (about 514 MB) with `kagglehub`, which needs a Kaggle account that has joined the competition.

- **To get predictions:** run `inference.ipynb` on a GPU. It downloads the trained model, transcribes the 100 test clips in about 6 minutes, and writes `submission.csv`.
- **To train again:** run `train.ipynb` on a GPU. To publish your own model, change the Hugging Face repository name and sign in with your own token.

Main libraries: PyTorch, Transformers, `jiwer`, `librosa`, `soundfile`, `kagglehub` and `huggingface_hub`.
