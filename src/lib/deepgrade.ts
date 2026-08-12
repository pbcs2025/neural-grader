export type Concept = {
  id: string;
  name: string;
  weight: number;
};

export type QuestionScheme = {
  id: string;
  number: string;
  prompt: string;
  maxMarks: number;
  concepts: Concept[];
  referenceAnswer: string;
};

export type ConceptResult = {
  concept: string;
  weight: number;
  covered: boolean;
  similarity: number;
  evidence: string;
};

export type QuestionResult = {
  question_number: string;
  prompt: string;
  max_marks: number;
  awarded_marks: number;
  semantic_similarity: number;
  baseline_similarity: number;
  concept_coverage: number;
  completeness: number;
  relevance: number;
  extracted_answer: string;
  page: number | null;
  ocr_confidence: number | null;
  region_image: string | null;
  diagram_detected: boolean;
  diagram_components: string[];
  concepts: ConceptResult[];
  feedback: string;
};

export type ModelComparison = {
  model: string;
  mae: number;
  rmse: number;
  pearson: number;
  spearman: number;
};

export type EvaluationResult = {
  id: string;
  total_awarded: number;
  total_max: number;
  percentage: number;
  ocr_model: string;
  semantic_model: string;
  sequence_model: string;
  pages: number;
  warnings: string[];
  questions: QuestionResult[];
  human_validation: ModelComparison[] | null;
};

export const PIPELINE_STAGES = [
  "Uploading",
  "Preprocessing pages",
  "Extracting handwriting (neural OCR)",
  "Detecting questions",
  "Understanding answers (BiLSTM / embeddings)",
  "Evaluating concepts",
  "Generating results",
] as const;

const API_KEY = "deepgrade.apiBase";
const RESULT_KEY = "deepgrade.result";
const SCHEME_KEY = "deepgrade.scheme";

export const DEFAULT_API_BASE = "http://localhost:8000";

export function getApiBase(): string {
  if (typeof window === "undefined") return DEFAULT_API_BASE;
  return window.localStorage.getItem(API_KEY) || DEFAULT_API_BASE;
}

export function setApiBase(value: string) {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(API_KEY, value.replace(/\/$/, ""));
}

export function saveResult(result: EvaluationResult) {
  window.sessionStorage.setItem(RESULT_KEY, JSON.stringify(result));
}

export function loadResult(): EvaluationResult | null {
  if (typeof window === "undefined") return null;
  const raw = window.sessionStorage.getItem(RESULT_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as EvaluationResult;
  } catch {
    return null;
  }
}

export function saveScheme(scheme: QuestionScheme[]) {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(SCHEME_KEY, JSON.stringify(scheme));
}

export function loadScheme(): QuestionScheme[] | null {
  if (typeof window === "undefined") return null;
  const raw = window.localStorage.getItem(SCHEME_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as QuestionScheme[];
  } catch {
    return null;
  }
}

export const ACCEPTED_TYPES = ["application/pdf", "image/png", "image/jpeg"];
export const MAX_FILE_BYTES = 25 * 1024 * 1024;

export function validateFiles(files: File[]): string | null {
  if (files.length === 0) return "Select at least one file.";
  for (const f of files) {
    if (!ACCEPTED_TYPES.includes(f.type)) {
      return `Unsupported file type: ${f.name}. Use PDF, PNG or JPG.`;
    }
    if (f.size > MAX_FILE_BYTES) {
      return `${f.name} is larger than 25 MB.`;
    }
  }
  return null;
}

export async function checkHealth(): Promise<{ ok: boolean; detail: string }> {
  try {
    const res = await fetch(`${getApiBase()}/api/health`);
    if (!res.ok) return { ok: false, detail: `HTTP ${res.status}` };
    const body = (await res.json()) as { ocr_model?: string; device?: string };
    return { ok: true, detail: `${body.ocr_model ?? "OCR"} · ${body.device ?? "cpu"}` };
  } catch {
    return { ok: false, detail: "Backend not reachable" };
  }
}

export async function runEvaluation(input: {
  scheme: QuestionScheme[];
  referenceFile: File | null;
  booklet: File[];
  useBilstm: boolean;
}): Promise<EvaluationResult> {
  const form = new FormData();
  form.append(
    "scheme",
    JSON.stringify({
      questions: input.scheme.map((q) => ({
        number: q.number,
        prompt: q.prompt,
        max_marks: q.maxMarks,
        reference_answer: q.referenceAnswer,
        concepts: q.concepts.map((c) => ({ name: c.name, weight: c.weight })),
      })),
      semantic_model: input.useBilstm ? "siamese_bilstm" : "sentence_transformer",
    }),
  );
  if (input.referenceFile) form.append("reference", input.referenceFile);
  for (const f of input.booklet) form.append("booklet", f);

  const res = await fetch(`${getApiBase()}/api/evaluate`, { method: "POST", body: form });
  if (!res.ok) {
    let detail = `Evaluation failed (HTTP ${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      /* keep default */
    }
    throw new Error(detail);
  }
  return (await res.json()) as EvaluationResult;
}

export function newQuestion(index: number): QuestionScheme {
  return {
    id: crypto.randomUUID(),
    number: `Q${index}`,
    prompt: "",
    maxMarks: 10,
    referenceAnswer: "",
    concepts: [{ id: crypto.randomUUID(), name: "", weight: 1 }],
  };
}

export const SAMPLE_SCHEME: QuestionScheme[] = [
  {
    id: "sample-1",
    number: "Q1",
    prompt: "Explain backpropagation in a neural network.",
    maxMarks: 10,
    referenceAnswer:
      "Backpropagation trains a neural network by first performing forward propagation to compute the output, then calculating the loss between prediction and target. The error is propagated backwards through the layers using the chain rule to obtain the gradient of the loss with respect to every weight. The weights are then updated by gradient descent, scaled by the learning rate.",
    concepts: [
      { id: "c1", name: "Forward propagation", weight: 2 },
      { id: "c2", name: "Loss calculation", weight: 2 },
      { id: "c3", name: "Error propagation with chain rule", weight: 3 },
      { id: "c4", name: "Weight update", weight: 2 },
      { id: "c5", name: "Learning rate", weight: 1 },
    ],
  },
  {
    id: "sample-2",
    number: "Q2",
    prompt: "Describe the CNN architecture with a suitable diagram.",
    maxMarks: 10,
    referenceAnswer:
      "A convolutional neural network stacks convolution layers that apply learnable filters to extract local features, followed by non-linear activation and pooling layers that downsample the feature maps. The final feature maps are flattened and passed to fully connected layers that produce the class scores through a softmax output layer.",
    concepts: [
      { id: "c6", name: "Convolution layer and filters", weight: 3 },
      { id: "c7", name: "Activation function", weight: 2 },
      { id: "c8", name: "Pooling layer", weight: 2 },
      { id: "c9", name: "Fully connected layer", weight: 2 },
      { id: "c10", name: "Softmax output", weight: 1 },
    ],
  },
];
