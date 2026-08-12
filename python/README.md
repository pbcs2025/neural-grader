# DeepGrade — Deep Learning-Based Handwritten Answer Evaluation System

DeepGrade reads a scanned handwritten answer booklet with a neural OCR model,
splits it question-wise, builds a **learned semantic representation** of every
answer, and awards marks concept by concept against a user-defined marking
scheme — with explainable, concept-level feedback.

No LLM API is used anywhere (no Gemini / OpenAI / Claude). All intelligence is
local PyTorch: TrOCR (ViT encoder + transformer decoder), a Sentence-BERT
encoder, and a **Siamese BiLSTM with attention trained in this repository**.

---

## 1. Problem statement

Manual evaluation of descriptive handwritten answers is slow, inconsistent
between evaluators, and gives students little diagnostic feedback. Existing
automated systems either grade only MCQs or reduce descriptive grading to
keyword matching, which rewards vocabulary rather than understanding.

## 2. Motivation

A deep-learning pipeline can read handwriting, model the *meaning* of a
sentence, and check whether each expected concept is genuinely present — which
keyword matching cannot do.

## 3. Objectives

1. Recognise handwritten answers with a deep neural OCR model.
2. Segment a booklet into question-wise answers.
3. Represent answers with word embeddings + recurrent / transformer encoders.
4. Award marks per concept using semantic similarity, not keyword presence.
5. Compare a traditional baseline with the deep models against human marks.
6. Demonstrate optimisation and regularisation experiments end-to-end.

## 4. Existing systems and their limitations

| System | Approach | Limitation |
| --- | --- | --- |
| OMR / MCQ graders | Template matching | Cannot handle descriptive answers |
| Keyword rubric tools | String / regex match | Synonyms and paraphrases score zero |
| Tesseract-based readers | Classical OCR | Poor accuracy on cursive handwriting |
| LLM-API graders (e.g. the reference AI Examiner project) | Remote LLM call | No local model, non-reproducible, no measurable DL contribution |

## 5. Proposed system

```
Handwritten booklet (PDF / images)
        ↓  preprocessing/image_prep.py      denoise · illumination · deskew · line segmentation
        ↓  models/ocr/trocr_engine.py       TrOCR — CNN/ViT encoder + transformer decoder
        ↓  evaluation/segmentation.py       question marker detection + fallbacks
        ↓  models/lstm/vocab.py             tokenisation + word-embedding lookup
        ↓  models/lstm/siamese_bilstm.py    BiLSTM + attention pooling  (Model B, trained here)
           models/semantic/sbert_encoder.py Sentence-BERT transformer     (Model B, pretrained)
           models/semantic/baseline_tfidf.py TF-IDF cosine                (Model A, baseline)
        ↓  evaluation/concept_scoring.py    per-concept similarity → weighted partial credit
        ↓  evaluation/diagram_detect.py     CNN (ResNet-18) figure detection
        ↓  backend/main.py                  FastAPI response → React results page
```

Every arrow above is a real function call in `backend/pipeline.py`.

## 6. Deep learning models and syllabus mapping

| Module | Concept | Where in the code |
| --- | --- | --- |
| 1 | ANN, forward propagation, backprop, activations | `SiameseSimilarity.head` (ReLU/sigmoid), `training/common.py::train_model` |
| 2 | Dropout, L2, batch norm, mini-batch GD, momentum/RMSProp/Adam, LR & hyperparameter tuning | `ModelConfig`, `build_optimizer`, `training/experiments/run_experiments.py` |
| 3 | CNN, image preprocessing, feature extraction | `preprocessing/image_prep.py`, TrOCR visual encoder, `evaluation/diagram_detect.py` |
| 4 | Word embeddings, RNN/LSTM/GRU, bidirectional modelling, attention | `models/lstm/siamese_bilstm.py` (`cell` = rnn/lstm/gru, `bidirectional`, `AttentionPool`) |
| 5 | NLP application, deep semantic understanding | `evaluation/concept_scoring.py`, `models/semantic/sbert_encoder.py` |

## 7. Dataset

* **Handwriting** — TrOCR is pretrained on the IAM handwriting database; it is
  used as a *pretrained* model and is not retrained here (clearly stated, not
  claimed as trained from scratch).
* **Semantic similarity / grading** — `training/datasets/short_answer_grading.csv`
  is a small, controlled, human-graded set built for this project
  (`question, reference_answer, student_answer, human_score, max_marks, concepts`).
  Add rows, or drop in a public short-answer dataset with the same columns.
* No metric in this repository is invented: the UI comparison table is rendered
  only from `training/results/validation.json`, which `training/evaluate.py`
  writes from actual predictions.

## 8. Training methodology

Siamese training on (reference, student, human score / max marks) triples with
MSE loss, mini-batch gradient descent, gradient clipping, and an 80/20 split.

```bash
python training/train_lstm.py                      # Exp 2 — LSTM
python training/train_bilstm.py --dropout 0.3 \
       --weight-decay 1e-4                          # Exp 3-5 — BiLSTM (+ dropout, + L2)
python training/experiments/run_experiments.py      # Exp 6-7 — optimizers, tuning, overfitting
python training/evaluate.py                         # human-graded validation table
```

`run_experiments.py` writes `training/results/exp5_regularisation.png`
(train vs validation loss with and without dropout / L2 / batch norm) — the
overfitting analysis — and `exp6_optimizers.png`.

## 9. Evaluation metrics

MAE, RMSE, Pearson r and Spearman ρ between model marks and human marks,
computed in `evaluation/metrics.py` for **Model A (TF-IDF)**, **Model B
(Sentence-BERT)** and **Model B (Siamese BiLSTM)**. The results page shows the
table so the baseline-vs-deep comparison is never hidden.

## 10. Installation

```bash
cd python
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

First run downloads the TrOCR and MiniLM checkpoints (needs internet once).
Frontend: `bun install && bun run dev`, then set the backend URL on the home
page (default `http://localhost:8000`).

## 11. How to run an evaluation

1. Configure questions, max marks, expected concepts and weights.
2. Type a reference answer per question (or upload a model-answer file).
3. Upload the handwritten booklet (PDF or page images).
4. Optionally switch the semantic model to **Siamese BiLSTM**.
5. Press **Evaluate answer sheet** and read the results page: total score,
   per-question marks, semantic similarity, concept coverage, completeness,
   ✓/✗ concept list, feedback, original page beside the extracted text, and the
   baseline-vs-deep validation table.

## 12. API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | model + device status |
| POST | `/api/ocr` | neural OCR only (debugging) |
| POST | `/api/evaluate` | full pipeline |
| GET | `/api/evaluation/{id}` | re-read an in-memory result |
| GET | `/api/validation` | human-vs-model metrics |

No auth, no database, no dashboards — by design.

## 13. Error handling

Invalid file types (415), empty or >25 MB uploads (400/413), unreadable PDFs,
missing reference answer or scheme (400/422), OCR checkpoint failure (503 with a
manual-transcript fallback), per-page OCR failures (collected as warnings) and
unexpected errors (500 with a readable message). The pipeline never silently
substitutes keyword matching for a deep model — it says so in `warnings`.

## 14. Tests

```bash
pytest tests/
```

## 15. Future scope

Fine-tune TrOCR on locally collected answer sheets; train the BiLSTM on a larger
graded corpus; attention-weight heat-maps in the UI; full diagram-semantics
grading with object detection; multilingual answer support.

## 16. References

* Li et al., *TrOCR: Transformer-based Optical Character Recognition with
  Pre-trained Models*, 2021.
* Reimers & Gurevych, *Sentence-BERT*, EMNLP 2019.
* Mueller & Thyagarajan, *Siamese Recurrent Architectures for Learning Sentence
  Similarity*, AAAI 2016.
* Hochreiter & Schmidhuber, *Long Short-Term Memory*, 1997.
* Srivastava et al., *Dropout*, JMLR 2014. Ioffe & Szegedy, *Batch
  Normalization*, 2015. Kingma & Ba, *Adam*, 2015.
* Marti & Bunke, *The IAM database*, 2002.

## 17. Acknowledgement

Inspired by the public **AI Examiner** project
(https://github.com/jayeshchaudhari4511/ai-examiner). DeepGrade has been
redesigned as a deep-learning-focused academic mini-project: no external LLM
API, no teacher/student management, no authentication, no database — the
deep learning pipeline is the project, and the interface is only its front door.
