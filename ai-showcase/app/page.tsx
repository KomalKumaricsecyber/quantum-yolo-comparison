"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";

type ArchKey = "hybrid" | "yolov8" | "yolo11" | "yolo12";
type DatasetKey = "dataset1" | "dataset2";

interface Detection {
  class: string;
  confidence: number;
  coordinates: [number, number, number, number];
}

interface CompareModelResult {
  model_id: string;
  inference_ms: number | null;
  detections: Detection[];
  error?: string;
}

interface PRPoint {
  recall: number;
  precision: number;
}

interface ModelMetric {
  id: string;
  name: string;
  precision: number;
  recall: number;
  f1: number;
  map50: number;
  map50_95: number;
  accuracy_curve: number[];
  pr_curve: PRPoint[];
  confusion_matrix: {
    labels: string[];
    matrix: number[][];
  };
}

interface DatasetMetrics {
  label: string;
  models: ModelMetric[];
}

type MetricsResponse = Record<DatasetKey, DatasetMetrics>;

const BACKEND_URL = "http://127.0.0.1:5000";

const ARCHS: { key: ArchKey; label: string; color: string }[] = [
  { key: "hybrid", label: "Hybrid Quantum", color: "#22d3ee" },
  { key: "yolov8", label: "YOLOv8", color: "#a78bfa" },
  { key: "yolo11", label: "YOLO11", color: "#34d399" },
  { key: "yolo12", label: "YOLO12", color: "#fbbf24" },
];

function LineChartSVG({
  title,
  xLabel,
  yLabel,
  points,
  color = "#22d3ee",
}: {
  title: string;
  xLabel: string;
  yLabel: string;
  points: { x: number; y: number; xText: string; yText: string }[];
  color?: string;
}) {
  const width = 520;
  const height = 240;
  const padL = 48;
  const padR = 20;
  const padT = 20;
  const padB = 38;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const coords = points.map((p, idx) => {
    const px =
      points.length === 1
        ? padL + plotW / 2
        : padL + (idx / (points.length - 1)) * plotW;
    const clampedY = Math.max(0, Math.min(1, p.y));
    const py = padT + (1 - clampedY) * plotH;
    return { ...p, px, py };
  });

  const polylinePts = coords.map((c) => `${c.px},${c.py}`).join(" ");

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950 p-3">
      <div className="text-xs font-semibold text-slate-200 mb-2">{title}</div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-56 overflow-visible">
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const yPos = padT + (1 - tick) * plotH;
          return (
            <g key={tick}>
              <line
                x1={padL}
                y1={yPos}
                x2={width - padR}
                y2={yPos}
                stroke="#1e293b"
                strokeDasharray="3 3"
              />
              <text
                x={padL - 8}
                y={yPos + 4}
                textAnchor="end"
                fontSize="10"
                fill="#94a3b8"
              >
                {(tick * 100).toFixed(0)}%
              </text>
            </g>
          );
        })}

        <line
          x1={padL}
          y1={padT}
          x2={padL}
          y2={height - padB}
          stroke="#475569"
          strokeWidth="1.2"
        />
        <line
          x1={padL}
          y1={height - padB}
          x2={width - padR}
          y2={height - padB}
          stroke="#475569"
          strokeWidth="1.2"
        />

        {coords.length > 1 && (
          <polyline
            fill="none"
            stroke={color}
            strokeWidth="2.5"
            points={polylinePts}
          />
        )}

        {coords.map((c, i) => (
          <g key={i}>
            <circle cx={c.px} cy={c.py} r="4.5" fill={color} stroke="#0f172a" strokeWidth="1.5" />
            <text
              x={c.px}
              y={c.py - 8}
              textAnchor="middle"
              fontSize="10"
              fill="#e2e8f0"
            >
              {c.yText}
            </text>
            <text
              x={c.px}
              y={height - padB + 15}
              textAnchor="middle"
              fontSize="10"
              fill="#94a3b8"
            >
              {c.xText}
            </text>
          </g>
        ))}

        <text
          x={padL + plotW / 2}
          y={height - 4}
          textAnchor="middle"
          fontSize="11"
          fill="#64748b"
        >
          {xLabel}
        </text>
        <text
          x="12"
          y={padT + plotH / 2}
          textAnchor="middle"
          fontSize="11"
          fill="#64748b"
          transform={`rotate(-90 12 ${padT + plotH / 2})`}
        >
          {yLabel}
        </text>
      </svg>
    </div>
  );
}

function ModelBoxCard({
  imageUrl,
  label,
  color,
  result,
  loading,
}: {
  imageUrl: string | null;
  label: string;
  color: string;
  result?: CompareModelResult;
  loading: boolean;
}) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [size, setSize] = useState({ natW: 1, natH: 1, renW: 1, renH: 1 });

  const syncSize = () => {
    const el = imgRef.current;
    if (!el) return;
    setSize({
      natW: el.naturalWidth || 1,
      natH: el.naturalHeight || 1,
      renW: el.clientWidth || 1,
      renH: el.clientHeight || 1,
    });
  };

  useEffect(() => {
    window.addEventListener("resize", syncSize);
    return () => window.removeEventListener("resize", syncSize);
  }, []);

  const sx = size.renW / size.natW;
  const sy = size.renH / size.natH;
  const detections = result?.detections || [];

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-900 p-3 flex flex-col gap-2.5">
      <div className="flex items-center justify-between">
        <span className="text-sm font-semibold" style={{ color }}>
          {label}
        </span>
        <span className="text-xs font-mono text-slate-400">
          {result?.inference_ms != null ? `${result.inference_ms} ms` : "--"}
        </span>
      </div>

      <div className="relative w-full aspect-[4/3] rounded bg-slate-950 border border-slate-800 overflow-hidden flex items-center justify-center">
        {imageUrl ? (
          <>
            <img
              ref={imgRef}
              src={imageUrl}
              alt={label}
              onLoad={syncSize}
              className="w-full h-full object-contain"
            />
            {detections.map((d, idx) => {
              const [x1, y1, x2, y2] = d.coordinates;
              return (
                <div
                  key={idx}
                  style={{
                    left: `${x1 * sx}px`,
                    top: `${y1 * sy}px`,
                    width: `${Math.max(0, (x2 - x1) * sx)}px`,
                    height: `${Math.max(0, (y2 - y1) * sy)}px`,
                    borderColor: color,
                  }}
                  className="absolute border-2 pointer-events-none"
                >
                  <span
                    style={{ backgroundColor: color }}
                    className="absolute -top-5 left-0 text-[10px] font-bold text-slate-950 px-1.5 py-0.5 rounded whitespace-nowrap"
                  >
                    {d.class} {(d.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              );
            })}
          </>
        ) : (
          <span className="text-xs text-slate-500">Image upload karo</span>
        )}

        {loading && (
          <div className="absolute inset-0 bg-slate-950/75 flex items-center justify-center text-xs text-cyan-300">
            Detecting...
          </div>
        )}
      </div>

      <div className="flex flex-wrap gap-1.5 min-h-[22px]">
        {detections.length > 0 ? (
          detections.map((d, i) => (
            <span
              key={i}
              className="text-[11px] px-2 py-0.5 rounded bg-slate-800 text-slate-200"
            >
              {d.class}: <strong>{(d.confidence * 100).toFixed(1)}%</strong>
            </span>
          ))
        ) : (
          <span className="text-[11px] text-slate-500">No detections</span>
        )}
      </div>
    </div>
  );
}

export default function Page() {
  const [dataset, setDataset] = useState<DatasetKey>("dataset1");
  const [confThreshold, setConfThreshold] = useState<number>(0.2);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [results, setResults] = useState<Record<string, CompareModelResult> | null>(null);
  const [loading, setLoading] = useState(false);

  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [graphType, setGraphType] = useState<"accuracy" | "pr" | "cm">("accuracy");

  useEffect(() => {
    fetch(`${BACKEND_URL}/api/metrics`)
      .then((r) => r.json())
      .then((d: MetricsResponse) => {
        setMetrics(d);
        setSelectedModelId(d?.dataset1?.models?.[0]?.id || "");
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!metrics) return;
    const list = metrics[dataset]?.models || [];
    if (list.length > 0 && !list.some((m) => m.id === selectedModelId)) {
      setSelectedModelId(list[0].id);
    }
  }, [dataset, metrics, selectedModelId]);

  const onSelectFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0] || null;
    setFile(f);
    setResults(null);
    setPreview(f ? URL.createObjectURL(f) : null);
  };

  const runCompare = async () => {
    if (!file) return;
    setLoading(true);
    try {
      const fd = new FormData();
      fd.append("image", file);
      fd.append("dataset", dataset);
      fd.append("conf", String(confThreshold));
      const res = await fetch(`${BACKEND_URL}/api/compare`, { method: "POST", body: fd });
      const data = await res.json();
      setResults(data.results || {});
    } finally {
      setLoading(false);
    }
  };

  const dsModels = metrics?.[dataset]?.models || [];
  const activeMetric = useMemo(
    () => dsModels.find((m) => m.id === selectedModelId) || dsModels[0] || null,
    [dsModels, selectedModelId]
  );

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 p-5 md:p-7">
      <div className="max-w-7xl mx-auto space-y-7">
        {/* Simple Top Controls */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-4">
          <h1 className="text-xl font-bold">Model Comparison</h1>

          <div className="flex flex-wrap items-center gap-2.5">
            <select
              value={dataset}
              onChange={(e) => setDataset(e.target.value as DatasetKey)}
              className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs"
            >
              <option value="dataset1">Dataset 1 (Aquarium)</option>
              <option value="dataset2">Dataset 2 (Underwater)</option>
            </select>

            <label className="text-xs text-slate-300 flex items-center gap-1.5 bg-slate-900 border border-slate-700 rounded-lg px-3 py-2">
              Conf:
              <input
                type="number"
                step="0.05"
                min="0.05"
                max="0.95"
                value={confThreshold}
                onChange={(e) => setConfThreshold(Number(e.target.value) || 0.2)}
                className="w-12 bg-transparent font-mono text-cyan-300 focus:outline-none"
              />
            </label>

            <label className="cursor-pointer bg-slate-900 hover:bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-xs">
              {file ? file.name : "Choose Image"}
              <input type="file" accept="image/*" onChange={onSelectFile} className="hidden" />
            </label>

            <button
              type="button"
              onClick={runCompare}
              disabled={!file || loading}
              className="bg-cyan-400 hover:bg-cyan-300 disabled:opacity-40 text-slate-950 font-bold rounded-lg px-4 py-2 text-xs cursor-pointer"
            >
              {loading ? "Running..." : "Compare All"}
            </button>
          </div>
        </div>

        {/* 4 Models Side-by-Side Boxes */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {ARCHS.map((a) => (
            <ModelBoxCard
              key={a.key}
              imageUrl={preview}
              label={a.label}
              color={a.color}
              result={results?.[a.key]}
              loading={loading}
            />
          ))}
        </div>

        {/* Comparison Table */}
        <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-900">
          <table className="w-full text-left text-xs border-collapse">
            <thead className="bg-slate-950 text-slate-400 uppercase border-b border-slate-800">
              <tr>
                <th className="py-3 px-4">Model</th>
                <th className="py-3 px-4">Precision</th>
                <th className="py-3 px-4">Recall</th>
                <th className="py-3 px-4">F1 Score</th>
                <th className="py-3 px-4">mAP@50</th>
                <th className="py-3 px-4">mAP@50-95</th>
                <th className="py-3 px-4">Objects</th>
                <th className="py-3 px-4">Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800">
              {dsModels.map((m) => {
                const archKey = ARCHS.find((a) => m.id.startsWith(a.key))?.key;
                const live = archKey ? results?.[archKey] : undefined;
                return (
                  <tr
                    key={m.id}
                    onClick={() => setSelectedModelId(m.id)}
                    className={`cursor-pointer ${
                      selectedModelId === m.id ? "bg-slate-800/80" : "hover:bg-slate-800/40"
                    }`}
                  >
                    <td className="py-2.5 px-4 font-semibold text-white">{m.name}</td>
                    <td className="py-2.5 px-4 font-mono">{m.precision.toFixed(3)}</td>
                    <td className="py-2.5 px-4 font-mono">{m.recall.toFixed(3)}</td>
                    <td className="py-2.5 px-4 font-mono">{m.f1.toFixed(3)}</td>
                    <td className="py-2.5 px-4 font-mono">{m.map50.toFixed(3)}</td>
                    <td className="py-2.5 px-4 font-mono">{m.map50_95.toFixed(3)}</td>
                    <td className="py-2.5 px-4 font-mono">{live ? live.detections.length : "-"}</td>
                    <td className="py-2.5 px-4 font-mono">
                      {live?.inference_ms != null ? `${live.inference_ms} ms` : "-"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Graphs & Confusion Matrix */}
        {activeMetric && (
          <div className="rounded-lg border border-slate-800 bg-slate-900 p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap gap-1.5">
                {dsModels.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setSelectedModelId(m.id)}
                    className={`px-3 py-1.5 rounded text-xs font-medium ${
                      selectedModelId === m.id
                        ? "bg-cyan-400 text-slate-950 font-bold"
                        : "bg-slate-800 text-slate-300"
                    }`}
                  >
                    {m.name}
                  </button>
                ))}
              </div>

              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={() => setGraphType("accuracy")}
                  className={`px-3 py-1.5 rounded text-xs ${
                    graphType === "accuracy" ? "bg-emerald-400 text-slate-950 font-bold" : "bg-slate-800"
                  }`}
                >
                  Accuracy Graph
                </button>
                <button
                  type="button"
                  onClick={() => setGraphType("pr")}
                  className={`px-3 py-1.5 rounded text-xs ${
                    graphType === "pr" ? "bg-emerald-400 text-slate-950 font-bold" : "bg-slate-800"
                  }`}
                >
                  Precision-Recall Graph
                </button>
                <button
                  type="button"
                  onClick={() => setGraphType("cm")}
                  className={`px-3 py-1.5 rounded text-xs ${
                    graphType === "cm" ? "bg-emerald-400 text-slate-950 font-bold" : "bg-slate-800"
                  }`}
                >
                  Confusion Matrix
                </button>
              </div>
            </div>

            {graphType === "accuracy" && (
              <LineChartSVG
                title={`${activeMetric.name} — Accuracy / mAP Curve`}
                xLabel="Epoch / Stage"
                yLabel="Score"
                color="#22d3ee"
                points={activeMetric.accuracy_curve.map((v, i) => ({
                  x: i,
                  y: v,
                  xText: `E${i + 1}`,
                  yText: `${(v * 100).toFixed(0)}%`,
                }))}
              />
            )}

            {graphType === "pr" && (
              <LineChartSVG
                title={`${activeMetric.name} — Precision-Recall Curve`}
                xLabel="Recall"
                yLabel="Precision"
                color="#34d399"
                points={activeMetric.pr_curve.map((pt) => ({
                  x: pt.recall,
                  y: pt.precision,
                  xText: pt.recall.toFixed(2),
                  yText: `${(pt.precision * 100).toFixed(0)}%`,
                }))}
              />
            )}

            {graphType === "cm" && (
              <div className="overflow-x-auto">
                <table className="border-collapse text-xs">
                  <thead>
                    <tr>
                      <th className="p-2 border border-slate-800 bg-slate-950 text-slate-400">
                        Actual \ Pred
                      </th>
                      {activeMetric.confusion_matrix.labels.map((lbl) => (
                        <th key={lbl} className="p-2 border border-slate-800 bg-slate-950 text-cyan-300">
                          {lbl}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {activeMetric.confusion_matrix.matrix.map((row, r) => (
                      <tr key={r}>
                        <td className="p-2 border border-slate-800 bg-slate-950 text-amber-300 font-semibold">
                          {activeMetric.confusion_matrix.labels[r]}
                        </td>
                        {row.map((val, c) => (
                          <td
                            key={c}
                            className={`p-2.5 border border-slate-800 text-center font-mono ${
                              r === c ? "bg-emerald-950/60 text-emerald-300 font-bold" : "bg-slate-950"
                            }`}
                          >
                            {val}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </main>
  );
}