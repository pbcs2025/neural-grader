import { useEffect, useMemo, useRef, useState } from "react";
import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { AlertCircle, BrainCircuit, PlayCircle, Server } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { SchemeEditor } from "@/components/deepgrade/SchemeEditor";
import { UploadZone } from "@/components/deepgrade/UploadZone";
import { PipelineProgress } from "@/components/deepgrade/PipelineProgress";
import {
  DEFAULT_API_BASE,
  PIPELINE_STAGES,
  SAMPLE_SCHEME,
  checkHealth,
  getApiBase,
  loadScheme,
  runEvaluation,
  saveResult,
  saveScheme,
  setApiBase,
  validateFiles,
  type QuestionScheme,
} from "@/lib/deepgrade";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "DeepGrade — Deep Learning Handwritten Answer Evaluation" },
      {
        name: "description",
        content:
          "DeepGrade evaluates handwritten answer booklets with neural OCR, BiLSTM semantic modelling and concept-level marking.",
      },
      { property: "og:title", content: "DeepGrade — Handwritten Answer Evaluation" },
      {
        property: "og:description",
        content:
          "Neural OCR plus Siamese BiLSTM semantic scoring for question-wise, concept-level handwritten answer evaluation.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: EvaluationPage,
});

function EvaluationPage() {
  const navigate = useNavigate();
  const [scheme, setScheme] = useState<QuestionScheme[]>(SAMPLE_SCHEME);
  const [reference, setReference] = useState<File[]>([]);
  const [booklet, setBooklet] = useState<File[]>([]);
  const [manualText, setManualText] = useState("");
  const [useBilstm, setUseBilstm] = useState(false);
  const [apiBase, setBase] = useState(DEFAULT_API_BASE);
  const [health, setHealth] = useState<{ ok: boolean; detail: string } | null>(null);
  const [stage, setStage] = useState(-1);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    const stored = loadScheme();
    if (stored?.length) setScheme(stored);
    setBase(getApiBase());
    void checkHealth().then(setHealth);
    return () => {
      if (timer.current) clearInterval(timer.current);
    };
  }, []);

  useEffect(() => {
    saveScheme(scheme);
  }, [scheme]);

  const totalMarks = useMemo(() => scheme.reduce((s, q) => s + q.maxMarks, 0), [scheme]);
  const running = stage >= 0;

  async function evaluate() {
    setError(null);
    if (scheme.length === 0) {
      setError("Add at least one question to the marking scheme.");
      return;
    }
    if (scheme.some((q) => q.concepts.filter((c) => c.name.trim()).length === 0)) {
      setError("Every question needs at least one expected concept.");
      return;
    }
    if (!scheme.some((q) => q.referenceAnswer.trim()) && reference.length === 0) {
      setError("Provide a reference answer (typed per question, or upload a file).");
      return;
    }
    const bookletError = validateFiles(booklet);
    if (bookletError && !manualText.trim()) {
      setError(`${bookletError} You can also paste transcribed text as a fallback.`);
      return;
    }
    if (reference.length > 0) {
      const refError = validateFiles(reference);
      if (refError) {
        setError(refError);
        return;
      }
    }

    setStage(0);
    timer.current = setInterval(
      () => setStage((s) => (s < PIPELINE_STAGES.length - 2 ? s + 1 : s)),
      1400,
    );

    try {
      const schemeWithFallback = manualText.trim()
        ? scheme.map((q) => ({ ...q, prompt: q.prompt }))
        : scheme;
      const result = await runEvaluation({
        scheme: schemeWithFallback,
        referenceFile: reference[0] ?? null,
        booklet,
        useBilstm,
      });
      setStage(PIPELINE_STAGES.length);
      saveResult(result);
      void navigate({ to: "/results" });
    } catch (e) {
      setError(
        e instanceof Error
          ? `${e.message} — make sure the DeepGrade Python backend is running (see python/README.md).`
          : "Unexpected error during evaluation.",
      );
      setStage(-1);
    } finally {
      if (timer.current) clearInterval(timer.current);
    }
  }

  return (
    <main className="mx-auto max-w-5xl px-4 py-10 md:py-14">
      <header className="border-b border-border pb-8">
        <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
          Deep Learning mini-project
        </p>
        <h1 className="mt-2 flex items-center gap-3 text-4xl font-semibold md:text-5xl">
          <BrainCircuit className="size-9 text-mark" />
          DeepGrade
        </h1>
        <p className="mt-3 max-w-2xl text-muted-foreground">
          Handwritten answer booklets are read by a neural OCR model (TrOCR), segmented
          question-wise, encoded with word embeddings and a Siamese BiLSTM / transformer
          sentence encoder, and marked concept by concept against your scheme.
        </p>
      </header>

      <section className="mt-8 paper flex flex-wrap items-end gap-4 rounded-lg p-4">
        <Server className="mt-6 size-4 text-muted-foreground" />
        <div className="min-w-56 flex-1">
          <Label htmlFor="api">Backend URL (FastAPI · PyTorch)</Label>
          <Input
            id="api"
            value={apiBase}
            onChange={(e) => {
              setBase(e.target.value);
              setApiBase(e.target.value);
            }}
          />
        </div>
        <Button
          type="button"
          variant="outline"
          onClick={() => void checkHealth().then(setHealth)}
        >
          Test connection
        </Button>
        {health && (
          <p
            className={`font-mono text-xs ${health.ok ? "text-success" : "text-destructive"}`}
          >
            {health.ok ? "online · " : "offline · "}
            {health.detail}
          </p>
        )}
      </section>

      <section className="mt-10">
        <h2 className="text-2xl font-semibold">1 · Evaluation scheme</h2>
        <p className="mb-4 mt-1 text-sm text-muted-foreground">
          Total paper marks: {totalMarks}
        </p>
        <SchemeEditor scheme={scheme} onChange={setScheme} />
      </section>

      <section className="mt-10 space-y-4">
        <h2 className="text-2xl font-semibold">2 · Reference answer</h2>
        <UploadZone
          id="reference"
          label="Upload model answer / marking scheme"
          hint="Optional when reference answers are typed per question above. PDF, PNG or JPG."
          files={reference}
          onFiles={setReference}
        />
      </section>

      <section className="mt-10 space-y-4">
        <h2 className="text-2xl font-semibold">3 · Student answer booklet</h2>
        <UploadZone
          id="booklet"
          label="Upload handwritten booklet"
          hint="A single PDF or multiple page images (JPG, JPEG, PNG)."
          multiple
          files={booklet}
          onFiles={setBooklet}
        />
        <div className="paper rounded-lg p-5">
          <Label htmlFor="fallback">Fallback transcript (used if OCR fails)</Label>
          <p className="mb-2 mt-1 text-sm text-muted-foreground">
            Paste text with question markers such as <span className="font-mono">Q1</span> on
            their own line to force question boundaries.
          </p>
          <Textarea
            id="fallback"
            rows={4}
            value={manualText}
            onChange={(e) => setManualText(e.target.value)}
            placeholder={"Q1\nBackpropagation works by…"}
          />
        </div>
        <div className="paper flex items-center justify-between gap-4 rounded-lg p-5">
          <div>
            <Label htmlFor="bilstm">Semantic model</Label>
            <p className="mt-1 text-sm text-muted-foreground">
              {useBilstm
                ? "Siamese BiLSTM (trained in training/train_bilstm.py)"
                : "Transformer sentence encoder (Sentence-BERT)"}
            </p>
          </div>
          <Switch id="bilstm" checked={useBilstm} onCheckedChange={setUseBilstm} />
        </div>
      </section>

      {error && (
        <div
          role="alert"
          className="mt-8 flex items-start gap-3 rounded-lg border border-destructive/40 bg-destructive/10 p-4 text-sm text-destructive"
        >
          <AlertCircle className="mt-0.5 size-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <section className="mt-8">
        <Button type="button" size="lg" disabled={running} onClick={() => void evaluate()}>
          <PlayCircle className="mr-2 size-5" />
          {running ? "Evaluating…" : "Evaluate answer sheet"}
        </Button>
        {running && (
          <div className="paper mt-6 rounded-lg p-5">
            <PipelineProgress stage={stage} />
          </div>
        )}
      </section>

      <footer className="mt-16 border-t border-border pt-6 font-mono text-xs text-muted-foreground">
        Pipeline: image preprocessing → neural OCR → question segmentation → embeddings →
        BiLSTM / transformer encoder → concept matching → mark calculation → feedback.
      </footer>
    </main>
  );
}
