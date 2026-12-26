/*
 * Measured results, read from the repository's committed results/*.json at
 * build time. The site never restates a number by hand, so it cannot drift
 * from what `kvfold benchmark` last measured.
 */
import gpt2Reconstruction from '../../../results/reconstruction.json';
import tinyllamaReconstruction from '../../../results/tinyllama/reconstruction.json';
import speedResults from '../../../results/speed.json';
import perplexityResults from '../../../results/perplexity.json';

type ReconstructionRow = {
  sample: string;
  label: string;
  method: string;
  rel_err_k: number;
  rel_err_v: number;
  ratio_achieved: number;
};

type Provenance = { git_commit: string; created: string; device: string; platform: string };

type ReconstructionFile = { provenance: Provenance; results: ReconstructionRow[] };

export type SeriesKey = 'jolt' | 'int' | 'low';

/** One plotted measurement: a contender on one layer (or the layer mean). */
export type Point = {
  label: string;
  series: SeriesKey;
  ratio: number;
  error: number;
  keyError: number;
  valueError: number;
};

export type ModelId = 'gpt2' | 'tinyllama';

export type Model = {
  id: ModelId;
  name: string;
  detail: string;
  layers: string[];
  commit: string;
};

export const series: Record<SeriesKey, { name: string; detail: string; color: string }> = {
  jolt: { name: 'JoLT', detail: 'Tucker factors + quantised residual', color: 'var(--series-1)' },
  int: { name: 'Integer quantisation', detail: 'int8 / int4 / int2, per channel', color: 'var(--series-2)' },
  low: { name: 'Low-rank SVD', detail: 'truncated SVD baseline', color: 'var(--series-3)' },
};

const files: Record<ModelId, ReconstructionFile> = {
  gpt2: gpt2Reconstruction as ReconstructionFile,
  tinyllama: tinyllamaReconstruction as ReconstructionFile,
};

function layerOf(sample: string): string {
  return sample.split('layer')[1] ?? sample;
}

function layersOf(id: ModelId): string[] {
  return [...new Set(files[id].results.map((r) => layerOf(r.sample)))];
}

export const models: Model[] = [
  {
    id: 'gpt2',
    name: 'GPT-2 small',
    detail: '12 heads × 256 tokens × 64, float16',
    layers: layersOf('gpt2'),
    commit: files.gpt2.provenance.git_commit.slice(0, 7),
  },
  {
    id: 'tinyllama',
    name: 'TinyLlama 1.1B',
    detail: '4 KV heads × 256 tokens × 64, float16',
    layers: layersOf('tinyllama'),
    commit: files.tinyllama.provenance.git_commit.slice(0, 7),
  },
];

function seriesOf(row: ReconstructionRow): SeriesKey | null {
  if (row.method === 'jolt') return row.label.startsWith('jolt=fp') ? null : 'jolt';
  if (row.method === 'low') return 'low';
  if (['int8', 'int4', 'int2'].includes(row.method)) return 'int';
  return null;
}

/** Root mean of the K and V squared relative errors: what JoLT's allocator minimises. */
function combined(keyError: number, valueError: number): number {
  return Math.sqrt((keyError ** 2 + valueError ** 2) / 2);
}

function mean(values: number[]): number {
  return values.reduce((sum, v) => sum + v, 0) / values.length;
}

/**
 * Points for one model, on one layer or averaged over its layers ('mean').
 * JoLT appears both at round targets (`jolt@4x`) and at each quantiser's exact
 * byte count (`jolt=int4`), the equal-memory comparison.
 */
export function points(model: ModelId, layer: string): Point[] {
  const rows = files[model].results.filter((r) => seriesOf(r) !== null);
  const chosen = layer === 'mean' ? rows : rows.filter((r) => layerOf(r.sample) === layer);
  const byLabel = new Map<string, ReconstructionRow[]>();
  for (const row of chosen) byLabel.set(row.label, [...(byLabel.get(row.label) ?? []), row]);
  return [...byLabel.entries()]
    .map(([label, group]) => ({
      label,
      series: seriesOf(group[0]!) as SeriesKey,
      ratio: mean(group.map((r) => r.ratio_achieved)),
      keyError: mean(group.map((r) => r.rel_err_k)),
      valueError: mean(group.map((r) => r.rel_err_v)),
      error: mean(group.map((r) => combined(r.rel_err_k, r.rel_err_v))),
    }))
    .sort((a, b) => a.ratio - b.ratio);
}

export type MatchedPair = { quantiser: string; baseline: Point; jolt: Point };

/** Equal-memory pairs: each quantiser next to JoLT at its exact byte count. */
export function matchedPairs(model: ModelId, layer: string): MatchedPair[] {
  const all = points(model, layer);
  return ['int8', 'int4', 'int2'].flatMap((quantiser) => {
    const baseline = all.find((p) => p.label === quantiser);
    const jolt = all.find((p) => p.label === `jolt=${quantiser}`);
    return baseline && jolt ? [{ quantiser, baseline, jolt }] : [];
  });
}

export type PerplexityRow = {
  model: string;
  method: string;
  /** Sink threshold the row ran with; null compresses sink tokens like the rest. */
  sinks: number | null;
  ratio_achieved: number;
  perplexity: number;
};

type PerplexityFile = {
  provenance: Provenance;
  parameters: { corpus: string; sequence_length: number; chunks: number; context: number; cache_dtype: string };
  results: PerplexityRow[];
};

const perplexityFile = perplexityResults as PerplexityFile;

export const perplexity = {
  parameters: perplexityFile.parameters,
  commit: perplexityFile.provenance.git_commit.slice(0, 7),
  models: [...new Set(perplexityFile.results.map((r) => r.model))],
  /**
   * The uncompressed baseline, then (quantiser, JoLT at the quantiser's bytes) pairs,
   * with sink tokens stored exactly (`sinks`) or compressed like the rest.
   */
  table(model: string, sinks: boolean) {
    const all = perplexityFile.results.filter((r) => r.model === model);
    const baseline = all.find((r) => r.method === 'none');
    const rows = all.filter((r) => (r.sinks !== null) === sinks);
    const pairs = ['int8', 'int4', 'int2'].flatMap((quantiser) => {
      const reference = rows.find((r) => r.method === quantiser);
      const jolt = rows.find((r) => r.method === `jolt=${quantiser}`);
      return reference && jolt ? [{ quantiser: reference, jolt }] : [];
    });
    return { baseline, pairs };
  },
  /** Perplexity of `method` with and without sinks, for the before/after comparison. */
  sinkEffect(model: string, method: string) {
    const rows = perplexityFile.results.filter((r) => r.model === model && r.method === method);
    const without = rows.find((r) => r.sinks === null);
    const withSinks = rows.find((r) => r.sinks !== null);
    return without && withSinks ? { without, with: withSinks } : null;
  },
};

type SpeedRow = { label: string; compress: { mean_ms: number }; restore: { mean_ms: number } };

/** Mean compress / restore milliseconds per K/V layer for a contender label, over GPT-2 layers. */
export function speed(label: string): { compress: number; restore: number } | null {
  const rows = (speedResults as { results: SpeedRow[] }).results.filter((r) => r.label === label);
  if (rows.length === 0) return null;
  return {
    compress: mean(rows.map((r) => r.compress.mean_ms)),
    restore: mean(rows.map((r) => r.restore.mean_ms)),
  };
}

export const provenance = {
  commit: files.gpt2.provenance.git_commit.slice(0, 7),
  device: files.gpt2.provenance.device.toUpperCase(),
};
