import { Plus, Trash2, X } from "lucide-react";
import type { QuestionScheme } from "@/lib/deepgrade";
import { newQuestion } from "@/lib/deepgrade";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";

type Props = {
  scheme: QuestionScheme[];
  onChange: (scheme: QuestionScheme[]) => void;
};

export function SchemeEditor({ scheme, onChange }: Props) {
  const update = (id: string, patch: Partial<QuestionScheme>) =>
    onChange(scheme.map((q) => (q.id === id ? { ...q, ...patch } : q)));

  return (
    <div className="space-y-4">
      {scheme.map((q, qi) => (
        <div key={q.id} className="paper rounded-lg p-4 md:p-5">
          <div className="flex flex-wrap items-end gap-3">
            <div className="w-24">
              <Label htmlFor={`num-${q.id}`}>Question</Label>
              <Input
                id={`num-${q.id}`}
                value={q.number}
                onChange={(e) => update(q.id, { number: e.target.value })}
              />
            </div>
            <div className="min-w-48 flex-1">
              <Label htmlFor={`prompt-${q.id}`}>Question text</Label>
              <Input
                id={`prompt-${q.id}`}
                placeholder="Explain backpropagation"
                value={q.prompt}
                onChange={(e) => update(q.id, { prompt: e.target.value })}
              />
            </div>
            <div className="w-28">
              <Label htmlFor={`marks-${q.id}`}>Max marks</Label>
              <Input
                id={`marks-${q.id}`}
                type="number"
                min={1}
                value={q.maxMarks}
                onChange={(e) => update(q.id, { maxMarks: Number(e.target.value) || 0 })}
              />
            </div>
            <Button
              type="button"
              variant="ghost"
              size="icon"
              aria-label={`Remove ${q.number}`}
              onClick={() => onChange(scheme.filter((x) => x.id !== q.id))}
            >
              <Trash2 className="size-4" />
            </Button>
          </div>

          <div className="mt-4">
            <Label htmlFor={`ref-${q.id}`}>Model / reference answer (optional)</Label>
            <Textarea
              id={`ref-${q.id}`}
              rows={3}
              placeholder="Reference answer used for semantic comparison…"
              value={q.referenceAnswer}
              onChange={(e) => update(q.id, { referenceAnswer: e.target.value })}
            />
          </div>

          <div className="mt-4">
            <Label>Expected concepts &amp; weights</Label>
            <div className="mt-2 space-y-2">
              {q.concepts.map((c) => (
                <div key={c.id} className="flex items-center gap-2">
                  <Input
                    aria-label="Concept"
                    placeholder="Concept, e.g. Weight update"
                    value={c.name}
                    onChange={(e) =>
                      update(q.id, {
                        concepts: q.concepts.map((x) =>
                          x.id === c.id ? { ...x, name: e.target.value } : x,
                        ),
                      })
                    }
                  />
                  <Input
                    aria-label="Weight"
                    type="number"
                    min={0}
                    step={0.5}
                    className="w-24"
                    value={c.weight}
                    onChange={(e) =>
                      update(q.id, {
                        concepts: q.concepts.map((x) =>
                          x.id === c.id ? { ...x, weight: Number(e.target.value) || 0 } : x,
                        ),
                      })
                    }
                  />
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    aria-label="Remove concept"
                    onClick={() =>
                      update(q.id, { concepts: q.concepts.filter((x) => x.id !== c.id) })
                    }
                  >
                    <X className="size-4" />
                  </Button>
                </div>
              ))}
            </div>
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="mt-2"
              onClick={() =>
                update(q.id, {
                  concepts: [
                    ...q.concepts,
                    { id: crypto.randomUUID(), name: "", weight: 1 },
                  ],
                })
              }
            >
              <Plus className="mr-1 size-4" /> Add concept
            </Button>
          </div>
          <p className="mt-3 font-mono text-xs text-muted-foreground">
            question {qi + 1} · total concept weight{" "}
            {q.concepts.reduce((s, c) => s + c.weight, 0)}
          </p>
        </div>
      ))}

      <Button
        type="button"
        variant="secondary"
        onClick={() => onChange([...scheme, newQuestion(scheme.length + 1)])}
      >
        <Plus className="mr-1 size-4" /> Add question
      </Button>
    </div>
  );
}
