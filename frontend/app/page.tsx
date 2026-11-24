"use client";

import { useEffect, useState } from "react";
import {
  VerdictInput,
  ModelInfo,
  fetchModels,
  generateVerdict,
  downloadPdf,
} from "@/lib/api";

const EMPTY_INPUT: VerdictInput = {
  court_name: "",
  case_number: "",
  judge_name: "",
  court_reporter_name: "",
  verdict_date: "",
  defendant_name: "",
  defendant_jmbg: "",
  defendant_residence: "",
  defense_attorney_name: "",
  defendant_additional_info: "",
  criminal_offense: "",
  charge_description: "",
  established_facts: "",
  decision_type: "",
  sentence: "",
};

type FieldDef = {
  key: keyof VerdictInput;
  label: string;
  type: "text" | "date" | "textarea" | "select";
  pattern?: RegExp;
  errorMessage?: string;
  options?: { value: string; label: string }[];
};

// `value` is the literal wire value matched against the backend schema and
// the fine-tuning data's decision_type enum — now Cyrillic everywhere too,
// so a generated prompt never mixes "Врста одлуке:" with a Latin value.
const DECISION_TYPES = [
  { value: "осуђујућа", label: "Осуђујућа" },
  { value: "ослобађајућа", label: "Ослобађајућа" },
  { value: "одбијајућа", label: "Одбијајућа" },
];

// Fields grouped by meaning and rendered as cards — extend a group here
// (and in backend schemas.py + prompt.py) when the final set of sections
// is decided. `pattern`/`errorMessage` add inline validation for fields
// with a fixed format.
const SECTIONS: { title: string; fields: FieldDef[] }[] = [
  {
    title: "Суд и предмет",
    fields: [
      { key: "court_name", label: "Назив суда", type: "text" },
      { key: "case_number", label: "Број предмета", type: "text" },
      { key: "judge_name", label: "Судија", type: "text" },
      { key: "court_reporter_name", label: "Записничар", type: "text" },
      { key: "verdict_date", label: "Датум доношења пресуде", type: "date" },
    ],
  },
  {
    title: "Окривљени",
    fields: [
      { key: "defendant_name", label: "Окривљени", type: "text" },
      {
        key: "defendant_jmbg",
        label: "ЈМБГ окривљеног",
        type: "text",
        pattern: /^\d{13}$/,
        errorMessage: "ЈМБГ мора имати тачно 13 цифара",
      },
      { key: "defendant_residence", label: "Пребивалиште окривљеног", type: "text" },
      {
        key: "defense_attorney_name",
        label: "Бранилац (адвокат) — остави празно ако се окривљени брани сам",
        type: "text",
      },
      {
        key: "defendant_additional_info",
        label:
          "Додатни лични подаци (занимање, место рођења, породично стање, ранија осуђиваност...)",
        type: "textarea",
      },
    ],
  },
  {
    title: "Кривично дело и одлука",
    fields: [
      { key: "criminal_offense", label: "Кривично дело", type: "text" },
      { key: "decision_type", label: "Врста одлуке", type: "select", options: DECISION_TYPES },
      { key: "charge_description", label: "Опис дела из оптужног акта", type: "textarea" },
      { key: "established_facts", label: "Утврђено чињенично стање", type: "textarea" },
      { key: "sentence", label: "Казна/мера или образложење одлуке", type: "textarea" },
    ],
  },
];

function fieldError(
  field: { pattern?: RegExp; errorMessage?: string },
  value: string
): string | null {
  if (field.pattern && value && !field.pattern.test(value)) {
    return field.errorMessage ?? "Неисправан формат";
  }
  return null;
}

function FormField({
  field,
  value,
  onChange,
}: {
  field: FieldDef;
  value: string;
  onChange: (value: string) => void;
}) {
  const err = fieldError(field, value);
  const className = `w-full rounded border px-3 py-2 ${
    err ? "border-red-500" : "border-gray-300"
  }`;

  return (
    <label className="block">
      <span className="mb-1 block text-sm font-medium">{field.label}</span>
      {field.type === "date" ? (
        <input
          type="date"
          className={className}
          value={value}
          onChange={(e) => onChange(e.target.value)}
        />
      ) : field.type === "textarea" ? (
        <textarea
          className={className}
          rows={3}
          value={value}
          onChange={(e) => onChange(e.target.value)}
        />
      ) : field.type === "select" ? (
        <select className={className} value={value} onChange={(e) => onChange(e.target.value)}>
          <option value="">Изаберите...</option>
          {field.options?.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
      ) : (
        <input className={className} value={value} onChange={(e) => onChange(e.target.value)} />
      )}
      {err && <span className="mt-1 block text-sm text-red-600">{err}</span>}
    </label>
  );
}

// Dev convenience: remembers the last-entered form values in this browser
// (nothing is sent anywhere) so repeated manual retesting during
// development doesn't mean retyping the whole form every time.
const DRAFT_STORAGE_KEY = "generator-presuda-draft";

export default function Home() {
  const [input, setInput] = useState<VerdictInput>(EMPTY_INPUT);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [model, setModel] = useState<string>("");
  const [useRag, setUseRag] = useState(false);
  const [numExamples, setNumExamples] = useState(3);
  const [verdictText, setVerdictText] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Restore the last draft once on mount. Merged over EMPTY_INPUT so a
  // field added later (not present in an old saved draft) still gets a
  // sensible default instead of `undefined`.
  useEffect(() => {
    try {
      const saved = localStorage.getItem(DRAFT_STORAGE_KEY);
      if (saved) setInput({ ...EMPTY_INPUT, ...JSON.parse(saved) });
    } catch {
      // Private browsing / blocked storage — just start from EMPTY_INPUT.
    }
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(DRAFT_STORAGE_KEY, JSON.stringify(input));
    } catch {
      // Storage full/blocked — not worth surfacing an error for a draft.
    }
  }, [input]);

  useEffect(() => {
    fetchModels()
      .then((m) => {
        setModels(m);
        if (m.length > 0) setModel(m[0].key);
      })
      .catch(() =>
        setError("Не могу да учитам листу модела — да ли је бекенд покренут?")
      );
  }, []);

  const setField = (key: keyof VerdictInput, value: string) =>
    setInput((prev) => ({ ...prev, [key]: value }));

  const hasErrors = SECTIONS.some((section) =>
    section.fields.some((field) => fieldError(field, input[field.key]) !== null)
  );

  const handleGenerate = async () => {
    setLoading(true);
    setError(null);
    try {
      setVerdictText(await generateVerdict(input, model, useRag, numExamples));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Грешка при генерисању");
    } finally {
      setLoading(false);
    }
  };

  const handleDownload = async () => {
    setError(null);
    try {
      await downloadPdf(input, verdictText);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Грешка при изради ПДФ-а");
    }
  };

  return (
    <main className="mx-auto max-w-6xl p-8">
      <h1 className="mb-6 text-2xl font-bold">Генератор пресуда</h1>

      {/* Input form, grouped by meaning */}
      <div className="grid gap-6 md:grid-cols-2 lg:grid-cols-3">
        {SECTIONS.map((section) => (
          <section key={section.title} className="space-y-3 rounded-lg border border-gray-200 p-4">
            <h2 className="text-lg font-semibold">{section.title}</h2>
            {section.fields.map((field) => (
              <FormField
                key={field.key}
                field={field}
                value={input[field.key]}
                onChange={(v) => setField(field.key, v)}
              />
            ))}
          </section>
        ))}
      </div>

      <div className="mt-6 flex flex-wrap items-end gap-4">
        <label className="block">
          <span className="mb-1 block text-sm font-medium">Модел</span>
          <select
            className="rounded border border-gray-300 px-3 py-2"
            value={model}
            onChange={(e) => setModel(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.key} value={m.key}>
                {m.label}
              </option>
            ))}
          </select>
        </label>

        <label className="flex items-center gap-2 pb-2">
          <input
            type="checkbox"
            checked={useRag}
            onChange={(e) => setUseRag(e.target.checked)}
          />
          <span className="text-sm font-medium">
            Користи RAG (примери по сличности уместо фиксног сета)
          </span>
        </label>

        <label className="block">
          <span className="mb-1 block text-sm font-medium">Број примера</span>
          <input
            type="number"
            min={1}
            max={10}
            disabled={!useRag}
            className="w-20 rounded border border-gray-300 px-3 py-2 disabled:opacity-50"
            value={numExamples}
            onChange={(e) => setNumExamples(Number(e.target.value))}
          />
        </label>

        <button
          className="rounded bg-blue-600 px-4 py-2 font-medium text-white disabled:opacity-50"
          onClick={handleGenerate}
          disabled={loading || !model || hasErrors}
        >
          {loading ? "Генерисање..." : "Генериши пресуду"}
        </button>
      </div>

      {error && <p className="mt-4 text-red-600">{error}</p>}

      {/* Result: review, edit, download */}
      <section className="mt-8 space-y-4">
        <h2 className="text-lg font-semibold">
          Генерисана пресуда (проверите и измените пре преузимања)
        </h2>
        <textarea
          className="h-[32rem] w-full rounded border border-gray-300 px-3 py-2 font-serif"
          value={verdictText}
          onChange={(e) => setVerdictText(e.target.value)}
          placeholder="Овде ће се приказати генерисана пресуда..."
        />
        <button
          className="rounded bg-green-700 px-4 py-2 font-medium text-white disabled:opacity-50"
          onClick={handleDownload}
          disabled={!verdictText}
        >
          Преузми ПДФ
        </button>
      </section>
    </main>
  );
}
