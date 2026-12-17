# SAPAssist AI architecture

## Components

1. **Data validation**: inspects raw Adaption exports without mutation.
2. **Preprocessing**: aliases, normalization, deduplication, splitting.
3. **Training integration**: hosted/Adaption is primary; local LoRA is opt-in.
4. **Inference**: loads a released Hugging Face model and validates JSON.
5. **API**: FastAPI health, metadata, single and batch prediction endpoints.
6. **Frontend**: Streamlit enterprise dashboard and session history.

## Data flow

Adaption export -> raw data -> validation report -> normalization -> deduplicated train/validation/test -> released model -> API -> frontend.

## Training lifecycle

The repository preserves the configured Adaption settings. It does not execute training automatically. A local optional pipeline requires explicit configuration, CUDA, sufficient memory, and the full Hugging Face/LoRA dependencies.

## Inference flow

The API model service loads one model at startup. Generated text is parsed as JSON, required fields are validated, and invalid responses produce a gateway error rather than fabricated content.

## Deployment

Deploy the FastAPI service with private Hugging Face credentials supplied through environment variables. Run Streamlit separately and point `SAPASSIST_API_URL` to the API. Store model credentials outside source control.
