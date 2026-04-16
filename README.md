## N-Gram Next-Word Predictor

This project builds a configurable n-gram language model from plain-text training files and uses stupid backoff to predict the next word for a user prompt.

## Setup

This project uses plain Python on Windows. Anaconda is not required.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Configuration

Runtime settings are loaded from [config/.env](config/.env).

Required values:

- `TRAIN_RAW_DIR`: folder containing one or more `.txt` training files
- `TRAIN_TOKENS`: output file for normalized training tokens
- `MODEL`: output file for saved model probabilities
- `VOCAB`: output file for saved vocabulary
- `UNK_THRESHOLD`: minimum token frequency required to stay in vocabulary
- `TOP_K`: number of predicted words to return
- `NGRAM_ORDER`: highest n-gram order to build and query

Example:

```env
TRAIN_RAW_DIR=data/raw/train/
TRAIN_TOKENS=data/processed/train_tokens.txt
MODEL=data/model/model.json
VOCAB=data/model/vocab.json
UNK_THRESHOLD=3
TOP_K=3
NGRAM_ORDER=4
```

## Training Data

Place your training `.txt` files inside `data/raw/train/`. The training step reads every `.txt` file in that folder, normalizes the text, writes the processed token stream, and saves the model artifacts.

Normalization rules:

- lowercase all text
- remove punctuation
- remove digits
- collapse repeated whitespace

## Usage

Train the model:

```powershell
python main.py --step train
```

Run interactive prediction:

```powershell
python main.py --step predict
```

Run one-shot prediction:

```powershell
python main.py --step predict --text "holmes looked at"
```

Type `quit` to leave the interactive predictor.

Run evaluation (extra credit):

```powershell
python main.py --step evaluate
```

Run UI mode (extra credit):

```powershell
python main.py --step ui
```

## Output Files

After training, the configured output paths will contain:

- `train_tokens.txt`: normalized corpus tokens separated by spaces
- `model.json`: one key per order, such as `1gram` through `4gram`
- `vocab.json`: vocabulary list including `<UNK>`

## Validation

Use this command for a lightweight syntax check:

```powershell
python -m compileall main.py src
```

Run tests (extra credit):

```powershell
pytest tests/
```

## Extra Credit Configuration

If you run evaluation, add these values in `config/.env`:

```env
EVAL_RAW_DIR=data/raw/eval/
EVAL_TOKENS=data/processed/eval_tokens.txt
```

Optional logging level:

```env
LOG_LEVEL=INFO
```
