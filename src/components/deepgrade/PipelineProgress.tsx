import { Check, Loader2, Circle } from "lucide-react";
import { PIPELINE_STAGES } from "@/lib/deepgrade";
import { cn } from "@/lib/utils";

export function PipelineProgress({ stage }: { stage: number }) {
  return (
    <ol className="space-y-2">
      {PIPELINE_STAGES.map((name, i) => {
        const done = i < stage;
        const active = i === stage;
        return (
          <li
            key={name}
            className={cn(
              "flex items-center gap-3 rounded-md px-3 py-2 text-sm transition-colors",
              active && "bg-accent/25 font-medium",
              !active && !done && "text-muted-foreground",
            )}
          >
            {done ? (
              <Check className="size-4 text-success" />
            ) : active ? (
              <Loader2 className="size-4 animate-spin" />
            ) : (
              <Circle className="size-4 opacity-40" />
            )}
            {name}
          </li>
        );
      })}
    </ol>
  );
}
