import { useEffect, useState } from "react";
import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowLeft, Check, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { loadResult, type EvaluationResult, type QuestionResult } from "@/lib/deepgrade";

export const Route = createFileRoute("/results")({
  head: () => ({
    meta: [
      { title: "Evaluation Results — DeepGrade" },
      {
        name: "description",
        content:
          "Question-wise marks, concept coverage, semantic similarity and explainable feedback produced by the DeepGrade deep learning pipeline.",
      },
      { property: "og:title", content: "Evaluation Results — DeepGrade" },
      {
        property: "og:description",
        content:
          "Concept-level marks with semantic similarity, baseline comparison and human-graded validation metrics.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: ResultsPage,
});

function Metric({ label, value }: { label: string; value: number }) {
  return (
    <div>
      <div className="flex justify-between text-xs text-muted-foreground">
        <span>{label}</span>
        <span className="font-mono">{Math.round(value * 100)}%</span>
      </div>
      <Progress value={value * 100} className="mt-1 h-1.5" />
    </div>
  );
}

function QuestionCard({ q }: { q: QuestionResult }) {
  return (
    <article className="paper rounded-lg p-5">
      <header className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-xl font-semibold">
          {q.question_number}
          {q.prompt ? <span className="text-muted-foreground"> — {q.prompt}</span> : null}
        </h3>
        <p className="font-mono text-lg text-mark">
          {q.awarded_marks.toFixed(1)} / {q.max_marks}
        </p>
      </header>

      <div className="mt-4 grid gap-3 md:grid-cols-3">
        <Metric label="Semantic similarity" value={q.semantic_similarity} />
        <Metric label="Concept coverage" value={q.concept_coverage} />
        <Metric label="Completeness" value={q.completeness} />
      </div>

      <div className="mt-5 grid gap-4 md:grid-cols-2">
        <div>
          <p className="mb-2 font-mono text-xs uppercase tracking-widest text-muted-foreground">
            Original handwriting {q.page !== null ? `· page ${q.page}` : ""}
          </p>
          {q.region_image ? (
            <img
              src={q.region_image}
              alt={`Handwritten answer region for ${q.question_number}`}
              className="w-full rounded-md border border-border"
              loading="lazy"
            />
          ) : (
            <div className="rounded-md border border-dashed border-border p-6 text-center text-sm text-muted-foreground">
              No page crop available
            </div>
          )}
        </div>
        <div>
          <p className="mb-2 font-mono text-xs uppercase tracking-widest text-muted-foreground">
            Extracted answer
            {q.ocr_confidence !== null
              ? ` · OCR confidence ${Math.round(q.ocr_confidence * 100)}%`
              : ""}
          </p>
          <p className="rule-line whitespace-pre-wrap rounded-md border border-border p-3 text-sm leading-7">
            {q.extracted_answer || "— no text extracted —"}
          </p>
        </div>
      </div>

      <div className="mt-5">
        <p className="mb-2 font-mono text-xs uppercase tracking-widest text-muted-foreground">
          Concept coverage
        </p>
        <ul className="grid gap-1.5 md:grid-cols-2">
          {q.concepts.map((c) => (
            <li key={c.concept} className="flex items-center gap-2 text-sm">
              {c.covered ? (
                <Check className="size-4 shrink-0 text-success" />
              ) : (
                <X className="size-4 shrink-0 text-destructive" />
              )}
              <span className={c.covered ? "" : "text-muted-foreground"}>{c.concept}</span>
              <span className="ml-auto font-mono text-xs text-muted-foreground">
                w{c.weight} · {Math.round(c.similarity * 100)}%
              </span>
            </li>
          ))}
        </ul>
      </div>

      <p className="mt-4 border-l-2 border-accent pl-3 text-sm leading-6">{q.feedback}</p>

      <p className="mt-3 font-mono text-xs text-muted-foreground">
        diagram detected: {q.diagram_detected ? "yes" : "no"}
        {q.diagram_components.length ? ` (${q.diagram_components.join(", ")})` : ""} · baseline
        TF-IDF similarity {Math.round(q.baseline_similarity * 100)}%
      </p>
    </article>
  );
}

function ResultsPage() {
  const [result, setResult] = useState<EvaluationResult | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    setResult(loadResult());
    setReady(true);
  }, []);

  if (!ready) return null;

  if (!result) {
    return (
      <main className="mx-auto max-w-3xl px-4 py-20 text-center">
        <h1 className="text-3xl font-semibold">No evaluation loaded</h1>
        <p className="mt-2 text-muted-foreground">
          Run an evaluation first — results are held in this browser session only.
        </p>
        <Button asChild className="mt-6">
          <Link to="/">Back to evaluation</Link>
        </Button>
      </main>
    );
  }

  return (
    <main className="mx-auto max-w-5xl px-4 py-10 md:py-14">
      <Button asChild variant="ghost" size="sm" className="mb-6">
        <Link to="/">
          <ArrowLeft className="mr-1 size-4" /> New evaluation
        </Link>
      </Button>

      <section className="paper rounded-lg p-6 md:p-8">
        <p className="font-mono text-xs uppercase tracking-[0.2em] text-muted-foreground">
          Total score
        </p>
        <h1 className="mt-1 text-5xl font-semibold">
          {result.total_awarded.toFixed(1)}{" "}
          <span className="text-muted-foreground">/ {result.total_max}</span>
        </h1>
        <p className="mt-1 text-2xl text-mark">{result.percentage.toFixed(1)}%</p>
        <Progress value={result.percentage} className="mt-4 h-2" />
        <p className="mt-4 font-mono text-xs text-muted-foreground">
          OCR: {result.ocr_model} · semantic: {result.semantic_model} · sequence:{" "}
          {result.sequence_model} · pages: {result.pages}
        </p>
        {result.warnings.length > 0 && (
          <ul className="mt-4 space-y-1 text-sm text-destructive">
            {result.warnings.map((w) => (
              <li key={w}>⚠ {w}</li>
            ))}
          </ul>
        )}
      </section>

      <section className="mt-8 space-y-6">
        {result.questions.map((q) => (
          <QuestionCard key={q.question_number} q={q} />
        ))}
      </section>

      {result.human_validation && result.human_validation.length > 0 && (
        <section className="paper mt-8 overflow-x-auto rounded-lg p-6">
          <h2 className="text-2xl font-semibold">Baseline vs deep learning</h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Agreement with human marks on the held-out graded set.
          </p>
          <table className="mt-4 w-full text-sm">
            <thead>
              <tr className="border-b border-border text-left font-mono text-xs uppercase text-muted-foreground">
                <th className="py-2">Model</th>
                <th className="py-2">MAE</th>
                <th className="py-2">RMSE</th>
                <th className="py-2">Pearson</th>
                <th className="py-2">Spearman</th>
              </tr>
            </thead>
            <tbody>
              {result.human_validation.map((m) => (
                <tr key={m.model} className="border-b border-border/60">
                  <td className="py-2">{m.model}</td>
                  <td className="py-2 font-mono">{m.mae.toFixed(3)}</td>
                  <td className="py-2 font-mono">{m.rmse.toFixed(3)}</td>
                  <td className="py-2 font-mono">{m.pearson.toFixed(3)}</td>
                  <td className="py-2 font-mono">{m.spearman.toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </main>
  );
}
