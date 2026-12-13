const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface VerdictInput {
  court_name: string;
  case_number: string;
  judge_name: string;
  court_reporter_name: string;
  verdict_date: string;
  defendant_name: string;
  defendant_jmbg: string;
  defendant_residence: string;
  defense_attorney_name: string;
  defendant_additional_info: string;
  criminal_offense: string;
  charge_description: string;
  established_facts: string;
  decision_type: string;
  sentence: string;
  hearing_info: string;
  appeal_deadline: string;
  appeal_court: string;
}

export interface ModelInfo {
  key: string;
  provider: string;
  label: string;
}

export async function fetchModels(): Promise<ModelInfo[]> {
  const res = await fetch(`${API_BASE}/api/models`);
  if (!res.ok) throw new Error("Failed to load models");
  return res.json();
}

export async function fetchFixedExampleCount(): Promise<number> {
  const res = await fetch(`${API_BASE}/api/fixed-examples`);
  if (!res.ok) throw new Error("Failed to load the fixed example count");
  return (await res.json()).count;
}

export async function generateVerdict(
  input: VerdictInput,
  model: string,
  useRag: boolean,
  numExamples: number
): Promise<string> {
  const res = await fetch(`${API_BASE}/api/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input, model, use_rag: useRag, num_examples: numExamples }),
  });
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail ?? `Generation failed (${res.status})`);
  }
  const data = await res.json();
  return data.text;
}

export async function downloadPdf(
  input: VerdictInput,
  verdictText: string
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/pdf`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ input, verdict_text: verdictText }),
  });
  if (!res.ok) throw new Error(`PDF generation failed (${res.status})`);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `presuda_${input.case_number.replace(/[/\s]/g, "-")}.pdf`;
  a.click();
  URL.revokeObjectURL(url);
}
