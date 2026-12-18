# Decode Vision — User Guide

## Launching Decode Vision
- **Windows Desktop Edition:** Launch **Decode Vision** from the Start Menu or Desktop shortcut. The bundled local AI engine starts automatically and closes when you exit.
- **Web Browser Edition (Netlify):** Open the deployed web app, ensure the local AI engine is running (`127.0.0.1:8765`), click **Authorize Session**, confirm the 6-digit pairing code at `http://127.0.0.1:8765/pair`, and paste the code into the pairing dialog.

## Using Primary Feature 1 — Handwriting DNA
1. Open **Handwriting DNA → Register Writer**.
2. Fill out the participant's name, optional age/notes, check the **Consented Participant Confirmation** box, and save the profile.
3. Upload **10–15 handwriting pages** (`PNG`, `JPG`, `JPEG`, `BMP`, or `PDF`). Inspect quality scores and remove/replace any flagged pages.
4. Open **Handwriting DNA → Train Model** and click **Start Training**. Monitor real epoch curves, GPU memory, and test evaluation metrics.
5. Open **Handwriting DNA → Check Writing DNA**, upload an unknown page, and review the candidate match or `Unknown / Unregistered Writer` open-set decision.

## Using Primary Feature 2 — Text, Character & Number Recognition
- **Digit Recognition:** Draw single digits or multi-digit numbers on the canvas and inspect 28×28 segmented inputs and class probabilities.
- **Character Recognition:** Draw uppercase (`A–Z`) or lowercase (`a–z`) letters and inspect top-5 probabilities plus visual ambiguity notes.
- **Word & Text Recognition:** Write or upload handwritten English lines, edit the recognized transcription, and export to **TXT**, **DOCX**, or **PDF**.

## Using Toolkit Labs
Open **Toolkit Labs** to access Printed OCR, Handwritten HTR, Image Processing Studio, Text Segmentation, Feature Extraction, Edge Detection, Document Scanner, Image Quality Analyzer, Model Performance Analyzer, and Dataset Explorer.
