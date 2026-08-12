import { useRef } from "react";
import { FileText, UploadCloud } from "lucide-react";
import { Button } from "@/components/ui/button";

type Props = {
  id: string;
  label: string;
  hint: string;
  multiple?: boolean;
  files: File[];
  onFiles: (files: File[]) => void;
};

export function UploadZone({ id, label, hint, multiple, files, onFiles }: Props) {
  const ref = useRef<HTMLInputElement>(null);

  return (
    <div className="paper rounded-lg p-5">
      <div className="flex items-start justify-between gap-4">
        <div>
          <h3 className="text-base font-semibold">{label}</h3>
          <p className="mt-1 text-sm text-muted-foreground">{hint}</p>
        </div>
        <Button type="button" variant="outline" onClick={() => ref.current?.click()}>
          <UploadCloud className="mr-2 size-4" /> Choose file{multiple ? "s" : ""}
        </Button>
      </div>

      <input
        id={id}
        ref={ref}
        type="file"
        className="sr-only"
        multiple={multiple}
        accept="application/pdf,image/png,image/jpeg"
        onChange={(e) => onFiles(Array.from(e.target.files ?? []))}
      />

      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          onFiles(Array.from(e.dataTransfer.files));
        }}
        className="mt-4 rounded-md border border-dashed border-border bg-muted/40 px-4 py-6 text-center text-sm text-muted-foreground"
      >
        {files.length === 0 ? (
          <span>Drop PDF, PNG or JPG here (max 25 MB each)</span>
        ) : (
          <ul className="space-y-1 text-left">
            {files.map((f) => (
              <li key={f.name} className="flex items-center gap-2 font-mono text-xs">
                <FileText className="size-4 shrink-0" />
                <span className="truncate">{f.name}</span>
                <span className="ml-auto shrink-0">{(f.size / 1024 / 1024).toFixed(2)} MB</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
