# DermaAware — AI Skin Lesion Risk Awareness Prototype

A student project prototype combining:
- HAM10000-based seven-class image classification
- Streamlit frontend
- Python inference backend
- Optional LLM-generated educational explanations
- SQLite-based persistent user history

> **Medical safety notice:** This is an educational prototype, not a medical device or diagnostic service. A model prediction is not a diagnosis. Do not use it to choose treatment or delay professional care. The LLM does not provide cures, prescriptions or guaranteed recovery timelines.

## 1. Project structure

```text
skin_lesion_awareness/
├── app.py
├── backend.py
├── database.py
├── llm_service.py
├── train_model.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── model/
│   └── README.md
└── data/
    └── README.md
```

After training, these generated files will also exist:
- `model/skin_model.keras`
- `model/labels.json`
- `data/dermaaware.db` (created automatically by the app)

## 2. Setup

Use Python 3.10 or 3.11 in a virtual environment.

### Windows

```bash
py -3.10 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If TensorFlow does not install on your machine, check its current Python/OS compatibility and install a supported version. Training may be slow without a compatible GPU.

## 3. Prepare HAM10000

Download the HAM10000 dataset from its official dataset source / a trusted academic host. Do not upload the full dataset to GitHub unless its license and hosting terms permit it.

Arrange the files like this:

```text
data/
├── HAM10000_metadata.csv
└── images/
    ├── ISIC_0024306.jpg
    ├── ISIC_0024307.jpg
    └── ...
```

The metadata CSV must contain `image_id` and `dx` columns. The training script searches `data/images/` and `data/HAM10000_images/`.

## 4. Train the model

```bash
python train_model.py
```

The script trains a MobileNetV2 transfer-learning classifier and saves:
- `model/skin_model.keras`
- `model/labels.json`

Training can take significant time. The first run may download ImageNet weights. Check the printed classification report and confusion matrix; do not claim a particular accuracy unless it is measured on a valid held-out test set.

**Important evaluation note:** HAM10000 includes multiple images associated with lesions/patients. For a stronger evaluation, use a patient-level split (for example, grouping by `lesion_id`) to reduce leakage. This starter training script uses a stratified image-level split for demonstration and should not be presented as clinical validation.

## 5. Run the application

Once the trained model and labels are in `model/`:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal.

Without the trained model, the interface will open, but image classification will not run. It will show a clear missing-model message rather than generating a fake prediction.

## 6. Optional LLM integration

The LLM integration is optional. It requires an API key and an internet connection.

### Windows PowerShell (current terminal only)

```powershell
$env:OPENAI_API_KEY="your-api-key"
$env:OPENAI_MODEL="gpt-4o-mini"
streamlit run app.py
```

Never commit your API key to GitHub. The app asks for explicit consent before sending the prediction and retrieved history to the LLM provider. Review the provider's data policies before using real personal health information.

If no API key is configured, the app displays a local explanation that the LLM is not configured.

## 7. How persistent memory works

- The user enters a non-identifying Profile ID.
- With consent, self-reported history and analysis outputs are saved in a local SQLite database.
- The history page retrieves previous notes and predictions for that Profile ID.
- The explanation flow can pass recent saved notes to the LLM after the user explicitly consents to that external transfer.
- Users can delete the saved records for a Profile ID.

This is basic local persistence, not secure multi-user authentication. Do not deploy it publicly with real health records without adding authentication, access controls, encryption, secure hosting and a privacy review.

## 8. HAM10000 classes

| Code | Dataset category |
|---|---|
| akiec | Actinic keratoses / intraepithelial carcinoma |
| bcc | Basal cell carcinoma |
| bkl | Benign keratosis-like lesions |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic nevi |
| vasc | Vascular lesions |

## 9. GitHub upload

1. Create a new GitHub repository.
2. Upload the source files and folders.
3. Do not upload `.venv/`, API keys, the SQLite database, or the HAM10000 dataset.
4. Do not upload the trained model unless you have checked file-size limits and redistribution permissions.
5. Keep the README and `.gitignore`.

## 10. Limitations to explain during evaluation

- The classifier is trained on dermatoscopic images, not necessarily ordinary phone-camera images.
- Dataset categories and model confidence do not establish a clinical diagnosis.
- Class imbalance can affect performance; report per-class precision, recall and F1-score.
- An LLM can explain model output but cannot make an uncertain prediction medically certain.
- Persistent memory stores user-provided notes; it does not independently verify medical history.
- A real clinical system would require rigorous external validation, privacy/security controls and medical oversight.
