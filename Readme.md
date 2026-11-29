# Georgian Spellchecker

A character-level sequence-to-sequence model (bidirectional GRU encoder, GRU decoder with Bahdanau attention) that takes a possibly misspelled Georgian word and returns the corrected word. It is trained entirely on synthetic errors that imitate how people mistype Georgian on a keyboard.

## Results

| Evaluation | Exact match |
| --- | --- |
| 500 random validation pairs | **333 / 500 (67%)** |
| 30 random validation pairs | 20 / 30 (67%) |
| 32 hand-written test words (`inference.ipynb`) | 24 / 32 (75%) |

Best validation loss 1.0897 (epoch 51 of 60), final training loss 0.8108.

How to read these numbers:

- About 39% of the validation pairs are already-correct words (14,021 of 36,000), and leaving them unchanged counts as a correct answer. The 67% therefore mixes "keep correct words" with "fix misspelled words". The accuracy on misspelled words alone has not been measured yet.
- Exact match is strict. Some predictions are plausible corrections that differ from the target word, and these are counted as errors.
- All validation errors are synthetic. No real human misspellings were used.

## Data

**Word list.** Words come from two open GitHub word lists (`akalongman/geo-words` and `bumbeishvili/GeoWordsDatabase`), about 190,000 raw tokens. They were filtered in five steps:

1. Length between 2 and 18 characters.
2. Georgian script only.
3. Characters rarer than 0.01% of all characters removed.
4. Words containing any letter pair (bigram) seen fewer than 3 times removed, which drops encoding artefacts.
5. The top 60,000 words kept, ranked by average character frequency.

The final list has 60,000 words, with a mean length of 8.7 characters.

**Split.** Words were split 90/10 *before* making training pairs, so no validation word appears in training. With 6 pairs per word this gives 324,000 training pairs (126,507 clean) and 36,000 validation pairs (14,021 clean).

**Error generator.** 35% of pairs keep the word unchanged. Of the corrupted words, 90% get one error and 10% get two. The error types are:

| Error type | Weight |
| --- | --- |
| Adjacent-key substitution | 0.30 |
| Same-key letter confusion | 0.25 |
| Deletion | 0.20 |
| Insertion (of an adjacent key) | 0.10 |
| Transposition of neighbouring letters | 0.10 |
| Final-consonant swap (თ ↔ დ) | 0.05 |

Keyboard knowledge comes from a 33-letter, 4-row Georgian layout with an adjacency map. Same-key pairs, which share a physical key across layouts, are წ/შ, ძ/ხ, ტ/თ, რ/ღ, ჩ/ც and ჭ/ჯ.

## Model

- Character vocabulary of 37 tokens (33 Georgian letters plus PAD, SOS, EOS and UNK).
- Encoder: 2-layer bidirectional GRU, embedding size 128, hidden size 512, dropout 0.4.
- Decoder: 2-layer GRU with Bahdanau attention over the encoder outputs.
- 12,210,469 trainable parameters.
- Inference uses greedy decoding.

## Training

- AdamW, learning rate 1e-3, weight decay 1e-4
- ReduceLROnPlateau (patience 5, factor 0.5)
- Label smoothing 0.1
- Gradient clipping at 1.0
- Batch size 256
- Teacher forcing decayed from 0.9 to a floor of 0.5
- Up to 60 epochs with early stopping (patience 12); all 60 epochs ran, at about 260 seconds per epoch on a Tesla T4
- Best checkpoint (lowest validation loss) saved to `georgian_spellcheck.pt`

## Examples (from the hand-written test set)

| Input | Prediction | Expected | Note |
| --- | --- | --- | --- |
| ღადიუმი | რადიუმი | რადიუმი | same-key confusion ღ → რ |
| გაჭავრდება | გაჯავრდება | გაჯავრდება | same-key confusion ჭ → ჯ |
| ავიაბილეთკი | ავიაბილეთი | ავიაბილეთი | wrong final letter |
| ახლებს | აახლებს | აახლებს | missing prefix letter, fixed |
| ემოყარა | ემოყარა | შემოყარა | missing prefix letter, not fixed |
| ხავიანი | ხავიანი | თავიანი | ambiguous short word, not fixed |
| განალიზებულია | განალიზებულია | გაანალიზებულია | missing vowel after the prefix, not fixed |

## Limitations

- Errors are synthetic, so the model learns the error patterns in the generator rather than real human mistakes.
- It reads one word at a time, with no sentence context. Words that are valid on their own but wrong in a sentence cannot be detected.
- Common failure cases: missing prefix vowels, very short ambiguous words, and errors inside the word root.
- The word list comes from open sources and contains rare and noisy words.
- Accuracy on misspelled words alone has not been reported separately.

## Files

| File | Purpose |
| --- | --- |
| `data_and_training.ipynb` | Word list download and filtering, error generator, model, training, loss curves, evaluation |
| `inference.ipynb` | Loads the checkpoint and exposes `correct_word(word, model_path)`, with a 32-word demo |
| `georgian_spellcheck.pt` | Best checkpoint (weights, vocabulary, hyper-parameters) |

## How to run

**Training:** run `data_and_training.ipynb` from top to bottom on a GPU. The first run downloads the word lists and caches the filtered list as `georgian_words_filtered.json`. The best model is saved as `georgian_spellcheck.pt`.

**Inference:** put `georgian_spellcheck.pt` next to `inference.ipynb`, run the first three cells, then call:

```python
correct_word("ღადიუმი", "georgian_spellcheck.pt")   # → "რადიუმი"
```