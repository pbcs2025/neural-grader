# DeepGrade AI

Build a Pure Deep Learning-Based Handwritten Answer Evaluation System

1. Project Overview

Build a complete, working web application called:

DeepGrade — Deep Learning-Based Handwritten Answer Evaluation System

The system should accept:

A model/reference answer or marking scheme

A student's handwritten answer booklet as PDF or images

A simple question-wise marking scheme

It should then use a Deep Learning pipeline to:

extract handwritten answers from the scanned answer booklet,

identify and separate answers question-wise,

understand the semantic meaning of the student's answer,

compare it with the reference answer and expected concepts,

assign marks according to the configured marking scheme,

provide concept-level feedback,

display the extracted answer and evaluation results.

This project is inspired by the following open-source repository:

Reference repository: https://github.com/jayeshchaudhari4511/ai-examiner

Use that repository only as a functional/reference inspiration. Do NOT copy its architecture or implementation.

The reference project uses React, Flask, MongoDB, EasyOCR and Google Gemini, and includes teacher/student management, authentication, history and other full-stack features. Those features are intentionally NOT required in this project.

2. IMPORTANT PROJECT REQUIREMENT

This is a COLLEGE DEEP LEARNING MINI-PROJECT.

The Deep Learning component must be the central part of the system.

DO NOT use:

Google Gemini

OpenAI API

Claude API

ChatGPT API

Any external LLM API

Rule-based keyword-only grading

Simple cosine similarity as the only evaluation method

The application must demonstrate actual Deep Learning concepts from the following syllabus:

Module 1

Artificial Neural Networks

Shallow and Deep Neural Networks

Forward propagation

Backpropagation

Activation functions

Module 2

L2 regularization

Dropout

Batch normalization

Mini-batch gradient descent

Gradient descent with momentum

RMSProp / Adam

Learning-rate tuning

Hyperparameter tuning

Module 3

Convolutional Neural Networks

Image preprocessing

Feature extraction

CNN-based recognition

Module 4

Sequence modelling

RNN

LSTM

GRU

Word embeddings

Bidirectional sequence modelling

Module 5

Autoencoders where useful

NLP applications

Deep Learning-based semantic understanding

The final project should clearly demonstrate these concepts in the implementation and documentation.

3. CORE USER WORKFLOW

Keep the frontend extremely simple.

There should be NO:

teacher registration

student registration

login

JWT authentication

database

teacher dashboard

student dashboard

user management

evaluation history

institution management

unnecessary admin panels

This is a mini-project, not a university management system.

The user should basically do this:

OPEN APPLICATION
       ↓
Set Evaluation Scheme
       ↓
Upload Model Answer / Reference
       ↓
Upload Handwritten Answer Booklet
       ↓
Click "Evaluate"
       ↓
Deep Learning Pipeline
       ↓
Results


That's it.

4. FRONTEND

Create a clean, modern, academic-looking interface.

The homepage should contain three main sections.

A. Evaluation Scheme

Allow the user to configure questions.

Example:

Question 1
Maximum Marks: 5

Expected Concepts:
[ Backpropagation ]
[ Gradient Descent ]
[ Weight Update ]

Question 2
Maximum Marks: 10

Expected Concepts:
[ CNN ]
[ Convolution ]
[ Pooling ]
[ Fully Connected Layer ]


The user should be able to:

add question

remove question

set maximum marks

enter expected concepts

optionally enter a reference/model answer

Make this simple.

5. B. Upload Reference Answer

Allow:

PDF

PNG

JPG

JPEG

The reference answer may be:

typed text

printed answer

handwritten answer

Prefer a simple text/reference-answer input for the prototype, but also support PDF/image upload where practical.

6. C. Upload Student Answer Booklet

Allow:

PDF

multiple images

JPG

JPEG

PNG

The UI should show:

Selected file: student_answer_booklet.pdf

Then:

[ Evaluate Answer Sheet ]

Add a progress indicator:

Uploading...
↓
Preprocessing pages...
↓
Extracting handwriting...
↓
Detecting questions...
↓
Understanding answers...
↓
Evaluating concepts...
↓
Generating results...


7. DEEP LEARNING PIPELINE

The following pipeline is REQUIRED.

                 INPUT
                   │
                   ▼
        Handwritten Answer Booklet
                   │
                   ▼
        Image Preprocessing
                   │
                   ▼
       Deep Learning OCR Model
                   │
                   ▼
        Extracted Question/Answer
                   │
                   ▼
       CNN / Deep Feature Extraction
                   │
                   ▼
      Sequence Representation Model
                   │
                   ▼
          BiLSTM / GRU
                   │
                   ▼
       Semantic Answer Representation
                   │
                   ▼
    Reference Answer Representation
                   │
                   ▼
       Semantic Similarity Model
                   │
                   ▼
       Concept-Level Evaluation
                   │
                   ▼
          Mark Calculation
                   │
                   ▼
        Explainable Feedback


8. HANDWRITING RECOGNITION

Use a genuine Deep Learning OCR approach.

Preferred approach:

TrOCR or another pretrained neural handwriting-recognition model

OR, if computational constraints make that impractical:

EasyOCR/PaddleOCR with a clearly documented Deep Learning-based recognition model.

Do NOT implement OCR using:

Tesseract alone

regular expressions

handcrafted character matching

The OCR stage should be Deep Learning based.

The system should preserve:

extracted text

page number

approximate answer location

confidence where available

9. QUESTION SEGMENTATION

The system should attempt to separate the student's booklet into question-wise answers.

For example:

Page 1

Q1
student answer...

Q2
student answer...

Page 2

Q3
student answer...


Use OCR output and question-number detection.

Do not require perfect segmentation.

Provide a fallback mechanism where the user can manually specify question boundaries if automatic detection fails.

10. SEMANTIC UNDERSTANDING

This is the MOST IMPORTANT part of the project.

Do NOT grade answers using simple keyword matching.

For each answer, generate a semantic representation using a Deep Learning model.

Use one of these approaches:

Preferred practical approach

A pretrained Sentence-BERT / Transformer-based sentence embedding model for semantic representation.

ALSO implement an academic baseline

Implement a Siamese BiLSTM / LSTM semantic similarity model.

The BiLSTM model should process:

Student Answer
       ↓
Word Embeddings
       ↓
BiLSTM
       ↓
Semantic Vector


and:

Reference Answer
       ↓
Word Embeddings
       ↓
BiLSTM
       ↓
Semantic Vector


Then compare the two learned representations.

This allows the project to explicitly demonstrate:

word embeddings

RNN

LSTM

BiLSTM

sequence modelling

which directly corresponds to the Deep Learning syllabus.

11. MODEL COMPARISON

The project should compare at least TWO approaches.

Model A — Baseline

TF-IDF / keyword similarity or a simple traditional similarity baseline.

Model B — Deep Learning

BiLSTM/Siamese BiLSTM or transformer-based semantic representation.

Compare:

correlation with human marks

MAE

RMSE

Pearson correlation

Spearman correlation

The purpose is to demonstrate:

Traditional similarity vs Deep Learning semantic understanding.

Do not hide this comparison.

It should be visible in the project report and results page.

12. CONCEPT-LEVEL MARKING

Do not simply produce:

Score = 7/10

Instead, evaluate individual concepts.

Example:

Question

Explain backpropagation.

Expected concepts:

✓ Forward propagation
✓ Loss calculation
✓ Error propagation
✓ Chain rule
✓ Weight update
✗ Learning rate


Result:

Concept Coverage: 5/6

Maximum Marks: 10

Awarded Marks: 8.2 / 10


The score should be calculated from the learned semantic/concept matching rather than simple keyword presence.

13. MARKING SCHEME

Allow the user to define:

Question: Q1
Maximum Marks: 10

Concept 1: Forward propagation
Weight: 2

Concept 2: Loss calculation
Weight: 2

Concept 3: Backpropagation
Weight: 3

Concept 4: Weight update
Weight: 2

Concept 5: Learning rate
Weight: 1


The system should use the Deep Learning semantic representation to determine whether each concept is sufficiently covered.

Make the weighting configurable.

14. ANSWER QUALITY ANALYSIS

For every answer, produce:

semantic similarity

concept coverage

relevance

completeness

estimated marks

maximum marks

missing concepts

Example:

Q1 — Backpropagation

Marks: 8.2 / 10

Semantic Similarity: 87%

Concept Coverage:
✓ Forward propagation
✓ Loss calculation
✓ Error propagation
✓ Weight update
✗ Learning rate

Feedback:
The answer correctly explains the main backpropagation process
and weight updates, but the explanation of the learning-rate
role is missing.


15. DIAGRAM HANDLING — IMPORTANT OPTIONAL FEATURE

If feasible, support answers containing diagrams.

Example:

Question:

Explain CNN architecture with a suitable diagram.

Student answer:

Text explanation
       +
CNN diagram


The system should detect whether a diagram exists.

For the first version, do NOT attempt perfect diagram semantic grading.

At minimum:

Diagram detected: YES


Optionally detect basic components such as:

input

convolution

pooling

fully connected

output

This can be implemented using CNN/object detection techniques if practical.

Keep this modular.

16. RESULTS PAGE

The result page should be visually strong but simple.

Show:

Overall Result

TOTAL SCORE

42.5 / 50

85%


Then show question cards.

Q1

8.2 / 10

Semantic Similarity     87%
Concept Coverage        83%
Completeness            80%

✓ Forward propagation
✓ Loss calculation
✓ Error propagation
✓ Weight update
✗ Learning rate


Q2

7.5 / 10
...


17. VISUAL EXPLANATION

Whenever possible, display the original answer image beside the extracted/evaluated answer.

Layout:

┌─────────────────────┬──────────────────────────┐
│ Original Handwriting│ Extracted Answer         │
│                     │                          │
│     IMAGE           │ "Backpropagation is..."  │
│                     │                          │
└─────────────────────┴──────────────────────────┘

                 ↓

┌─────────────────────────────────────────────────┐
│ Evaluation                                     │
│                                                 │
│ Score: 8.2 / 10                                │
│ Concept Coverage: 83%                           │
│ Semantic Similarity: 87%                       │
└─────────────────────────────────────────────────┘


18. MODEL TRAINING / EXPERIMENT MODULE

The project must include a proper Deep Learning experimentation component.

Create a separate Python training module/notebook.

Include:

Experiment 1

Baseline traditional similarity.

Experiment 2

Basic LSTM semantic model.

Experiment 3

BiLSTM semantic model.

Experiment 4

BiLSTM + dropout.

Experiment 5

BiLSTM + L2 regularization.

Experiment 6

Compare optimizers:

SGD

Adam

RMSProp

Experiment 7

Hyperparameter tuning:

learning rate

batch size

hidden units

dropout rate

Record:

training loss

validation loss

MAE

RMSE

correlation

Generate plots.

This is REQUIRED because this is a Deep Learning course project, not merely a web application.

19. OVERFITTING ANALYSIS

The project should demonstrate at least one experiment showing the effect of:

dropout

L2 regularization

batch normalization where appropriate

Show:

Training Loss vs Validation Loss


and explain how regularization affects generalization.

20. DATASET

Use publicly available datasets where appropriate for:

Handwriting recognition

Use an established handwriting dataset compatible with the selected OCR/model.

Semantic similarity

Use a suitable semantic textual similarity / paraphrase dataset.

Answer grading

Use an educational short-answer dataset where licensing permits.

If a large suitable handwritten-answer dataset is unavailable, create a small controlled evaluation dataset:

Question
Reference Answer
Student Answer
Human Score
Expected Concepts


The system should NOT fabricate evaluation metrics.

If training data is insufficient, clearly label the model as pretrained/fine-tuned rather than pretending it was trained from scratch.

21. HUMAN-GRADED VALIDATION

This is important.

Create a small test set of answers that have been manually graded.

Example:

Answer ID | Human Mark | DL Mark
A01       | 8           | 8.2
A02       | 5           | 5.4
A03       | 9           | 8.7


Calculate:

MAE

RMSE

Pearson correlation

Spearman correlation

The system should explicitly compare AI-generated marks against human marks.

This makes the project scientifically defensible.

22. TECHNOLOGY STACK

Prefer:

Frontend

React + Vite

Tailwind CSS

Simple responsive interface.

Backend

Python + Flask or FastAPI.

Prefer FastAPI if convenient.

Deep Learning

Python

PyTorch OR TensorFlow/Keras.

Choose ONE framework and use it consistently.

Prefer PyTorch if it makes the NLP/OCR models easier to integrate.

Models

Possible components:

TrOCR / neural OCR

CNN

LSTM

BiLSTM

GRU

Sentence-BERT / transformer baseline

Siamese network

embeddings

No database required.

Use temporary files/session state.

23. PROJECT ARCHITECTURE

Use a clean architecture:

deepgrade/
│
├── frontend/
│
├── backend/
│
├── models/
│   ├── ocr/
│   ├── semantic/
│   ├── lstm/
│   └── checkpoints/
│
├── training/
│   ├── datasets/
│   ├── train_lstm.py
│   ├── train_bilstm.py
│   ├── evaluate.py
│   └── experiments/
│
├── preprocessing/
│
├── evaluation/
│
├── notebooks/
│
├── tests/
│
└── README.md


Keep model-training code separate from the web application.

24. API DESIGN

Create only the necessary APIs.

For example:

POST /api/upload-reference
POST /api/upload-answer-booklet
POST /api/evaluate
GET  /api/evaluation/{id}
POST /api/ocr


No:

/auth/login
/auth/register
/teachers
/students
/admin
/history


unless absolutely required by the implementation.

25. ERROR HANDLING

The application must gracefully handle:

invalid file types

very large files

unreadable PDF

poor-quality handwriting

OCR failure

missing question numbers

missing reference answer

missing marking scheme

model loading failure

Never crash with an unhandled exception.

Display useful messages to the user.

26. FRONTEND DESIGN REQUIREMENT

The frontend should NOT become the main focus.

It should be approximately:

Page 1 — Evaluation

DeepGrade

[ Configure Marking Scheme ]

[ Upload Reference Answer ]

[ Upload Student Answer Booklet ]

[ Evaluate ]


Page 2 — Results

Overall Score
Question-wise Results
Concept Coverage
Semantic Similarity
Feedback
Original Answer / Extracted Answer


That's enough.

Avoid:

complex dashboards

login screens

student portals

teacher portals

management screens

profile pages

unnecessary animations

unnecessary database work

Spend development effort on the Deep Learning pipeline.

27. IMPORTANT: DO NOT FAKE DEEP LEARNING

Do NOT create a frontend that simply sends the answer to an LLM/API and displays the response.

The project must have actual Python Deep Learning models.

The README must clearly explain:

Image
 ↓
Neural OCR
 ↓
Text
 ↓
Embedding
 ↓
BiLSTM / Transformer
 ↓
Semantic representation
 ↓
Concept comparison
 ↓
Scoring


Every important DL stage must be traceable to actual code.

28. BASELINE VS PROPOSED MODEL

The project should clearly define:

Baseline

Traditional text similarity / keyword matching.

Proposed

Deep Learning-based semantic evaluation.

Optionally:

Advanced

BiLSTM + attention or transformer-based semantic representation.

The results should demonstrate whether the Deep Learning model actually improves evaluation quality.

29. EXPLAINABILITY

Do not simply output marks.

Show why marks were assigned.

For example:

Question 3

Human/reference concepts:
• CNN
• Convolution
• Pooling
• Activation
• Fully connected layer

Student coverage:
✓ CNN
✓ Convolution
✓ Pooling
✗ Activation
✓ Fully connected layer

Final score: 8/10


If attention/importance scores are available, visualize them.

30. README REQUIREMENTS

Create a professional README containing:

Project title

Problem statement

Motivation

Objectives

Existing systems

Limitations of existing approaches

Proposed system

System architecture

Deep Learning models

Dataset

Training methodology

Evaluation metrics

Experimental results

Screenshots

Installation

How to run

Future scope

References

Clearly state that this project is inspired by the public AI Examiner repository:

https://github.com/jayeshchaudhari4511/ai-examiner

but has been redesigned as a Deep Learning-focused academic mini-project with a simplified interface and no teacher/student management system.

31. DEVELOPMENT STRATEGY

Do NOT try to build everything simultaneously.

Build in this order:

Phase 1

Create the backend and frontend upload interface.

Phase 2

Implement PDF/image preprocessing.

Phase 3

Implement handwriting OCR.

Phase 4

Implement question segmentation.

Phase 5

Implement baseline similarity.

Phase 6

Implement BiLSTM semantic model.

Phase 7

Implement concept-level scoring.

Phase 8

Implement result visualization.

Phase 9

Add model comparison and evaluation metrics.

Phase 10

Polish UI and documentation.

At every phase, keep the application runnable.

32. IMPORTANT AGENT BEHAVIOR

You are an autonomous coding agent.

Before writing large amounts of code:

Inspect the current project structure.

Decide the architecture.

Identify dependencies.

Implement incrementally.

Run the application.

Test every major API.

Fix errors before moving forward.

Do not create fake placeholder functionality for the Deep Learning pipeline.

If a particular model is too computationally expensive for local execution, choose a lighter pretrained model or provide a CPU-compatible fallback while keeping the architecture genuinely Deep Learning-based.

Do not silently replace a Deep Learning model with keyword matching.

33. FINAL ACCEPTANCE CRITERIA

The project is considered complete only when a user can:

Open the application.

Configure questions and marks.

Enter/upload reference answers.

Upload a handwritten answer booklet.

Start evaluation.

See the OCR-extracted answers.

See question-wise semantic evaluation.

See concept coverage.

See marks.

See meaningful feedback.

Compare the AI score with human/reference scoring where test data is available.

And the project must contain actual Deep Learning implementation involving:

CNN/deep visual processing

sequence modelling

LSTM/BiLSTM/GRU

semantic embeddings

optimization

regularization

evaluation metrics

The application must remain simple.

The frontend is only the interface. The Deep Learning pipeline is the project.

This project was built with [Lovable](https://lovable.dev).

## Build with Lovable

Continue developing this project in the [Lovable editor](https://lovable.dev/projects/96a8a110-83b5-404e-8e28-ade753e1b2d6).

- **Ship faster**: describe what you want to build and Lovable handles the code.
- **Stay in sync**: every change made in Lovable is committed straight to this repository.
- **Full ownership**: this code is yours. Push to `main` on GitHub and your changes sync back into Lovable, ready for your next prompt.

## Development

Prefer working locally? You need Node.js and npm — [install with nvm](https://github.com/nvm-sh/nvm#installing-and-updating).

```sh
git clone <this-repository-url>
cd <repository-name>
npm i
npm run dev
```
