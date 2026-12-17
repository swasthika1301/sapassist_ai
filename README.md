# SAPAssist AI

SAPAssist AI analyzes SAP support tickets and produces structured module, priority, summary, troubleshooting, and next-action results.

## Important boundaries

- The actual Adaption/AutoScientist exported dataset is the source of truth.
- Mixtral 46.7B is not downloaded or trained automatically.
- No evaluation scores or records are fabricated.
- No credentials or model weights are committed.

## Architecture

Raw Adaption exports are validated, normalized, deduplicated, and split into independent train, validation, and test JSONL files. A released Hugging Face model performs inference. FastAPI exposes the service and Streamlit provides the dashboard.

## Setup

```powershell
cd C:\Users\sawst\sapassist-ai
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set optional private-model access:

```powershell
$env:HF_TOKEN="..."
$env:SAPASSIST_MODEL_ID="organization/released-sapassist-model"
```

## Dataset

Place only the exported Adaption files in `data/raw/`. Supported formats are JSON, JSONL, and CSV. Raw and processed datasets are ignored by Git.

```powershell
python -m src.data_validation --input data/raw --output-dir results
python -m src.preprocessing --input data/raw --output-dir data/processed --seed 42
```

## Training

Adaption/AutoScientist is the primary training environment. The repository configuration specifies Mixtral 8x7B Instruct v0.1, LoRA rank 32, alpha 64, target modules `q_proj/k_proj/v_proj/o_proj`, 3 epochs, cosine scheduling, warmup 0.03, and gradient clipping 1.0.

Local training is intentionally disabled. It can be enabled only with both `training.enabled: true` and `--allow-local-training`; hardware and dependency guards must pass.

## Evaluation

```powers
python -m src.evaluate --test data/processed/test.jsonl --base-model mistralai/Mixtral-8x7B-Instruct-v0.1 --fine-tuned-model ORGANIZATION/MODEL
```

Evaluation computes module/priority classification metrics and JSON completeness only from real test predictions. Resolution relevance requires human review.

## Run

```powershell
uvicorn app.main:app --reload
streamlit run app.py
pytest -q
```

API documentation: `http://127.0.0.1:8000/docs`

Example:

```powershell
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"ticket_description\":\"Unable to create a purchase order in SAP.\"}"
```

## Limitations

- The model artifact and Adaption export are external and may require credentials.
- CPU Mixtral inference is slow and may be infeasible.
- Human resolution review is required; automated metrics do not measure operational correctness.
