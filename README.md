# SlidingRank

**High‑performance numeric, search, parsing and ML primitives for .NET** — SIMD math, dense embedding matrices, Random‑Hyperplane LSH + exact rerank ANN, zero‑allocation UTF‑8 ingestion, fast constant/runtime integer division, a compiled expression engine (`FastCalc`) and a lookup/kNN classifier that outperforms general‑purpose ML runtimes on low‑dimensional tabular inference.

[![NuGet](https://img.shields.io/badge/NuGet-SlidingRank-004880?logo=nuget)](https://www.nuget.org/packages/SlidingRank/)
![.NET](https://img.shields.io/badge/.NET-8.0-512BD4?logo=dotnet)
![SIMD](https://img.shields.io/badge/SIMD-AVX2%20%7C%20Vector%3CT%3E-success)
![Allocations](https://img.shields.io/badge/hot%20paths-zero%20alloc-brightgreen)

---

## Table of Contents

1. [Why SlidingRank](#why-slidingrank)
2. [Installation](#installation)
3. [Feature Matrix](#feature-matrix)
4. [Quick Start](#quick-start)
5. [User Guide (Wiki)](#user-guide-wiki)
   - [1. Sliding‑block numeric evaluation](#1-slidingblock-numeric-evaluation)
   - [2. Adaptive block sizing](#2-adaptive-block-sizing)
   - [3. Zero‑allocation integer decomposition](#3-zeroallocation-integer-decomposition)
   - [4. Fast integer division (constant & runtime divisors)](#4-fast-integer-division-constant--runtime-divisors)
   - [5. Embeddings: exact search, kNN and ANN (LSH + rerank)](#5-embeddings-exact-search-knn-and-ann-lsh--rerank)
   - [6. SIMD vector math](#6-simd-vector-math)
   - [7. Zero‑allocation UTF‑8 / CSV ingestion](#7-zeroallocation-utf8--csv-ingestion)
   - [8. FastCalc: a compiled expression engine](#8-fastcalc-a-compiled-expression-engine)
   - [9. SlidingRank.ML: lookup + kNN classifier](#9-slidingrankml-lookup--knn-classifier)
   - [10. Decision engine, CRC32 and persistence](#10-decision-engine-crc32-and-persistence)
6. [Benchmarks](#benchmarks)
   - [Environment](#environment)
   - [How the benchmarks were run](#how-the-benchmarks-were-run)
   - [Results & interpretation](#results--interpretation)
   - [When each primitive wins (and when it does not)](#when-each-primitive-wins-and-when-it-does-not)
7. [Where SlidingRank is used](#where-slidingrank-is-used)
8. [Application domains](#application-domains)
9. [Design principles](#design-principles)
10. [Compatibility & requirements](#compatibility--requirements)
11. [License](#license)

---

## Why SlidingRank

SlidingRank is a collection of **cache‑aware, allocation‑free, SIMD‑accelerated** building blocks that solve a recurring problem in high‑throughput .NET services: the standard library is correct and convenient, but its generality costs CPU cycles and GC pressure on the hottest inner loops.

SlidingRank attacks four cost centers at once:

| Cost center | Standard .NET | SlidingRank approach |
|---|---|---|
| **Per‑element math** | scalar loops, `Math.Pow`, `Math.Log` | finite‑domain lookup tables + sliding digit blocks + SIMD accumulation |
| **GC allocations** | `string.Split`, boxing, LINQ, `IEnumerable` iterators | `Span<T>`, `ArrayPool<T>`, `stackalloc`, flat matrices |
| **Nearest‑neighbor search** | exact O(N·D) scans | Random‑Hyperplane LSH candidate generation + exact rerank |
| **Tabular ML inference** | pipeline transforms, row‑object materialization | quantized hash lookup + indexed kNN fallback |

Every public hot path is designed to be **predictable** (no hidden allocations, deterministic results) and **composable** (plain structs, spans, no DI container required).

---

## Installation

```bash
dotnet add package SlidingRank
```

```xml
<PackageReference Include="SlidingRank" Version="1.1.8" />
```

Target framework: **.NET 8.0**. No third‑party runtime dependencies for the core; the ML comparison benchmark optionally references `Microsoft.ML` but the library itself does not require it.

---

## Feature Matrix

| Namespace | Component | Purpose |
|---|---|---|
| `SlidingRank.Core` | `IRankDecomposer<T>`, `RankBlock`, `RankArray<T>`, `RankTable<K,V>`, `FastRankTable<T>` | Rank/positional decomposition primitives and lazy lookup tables |
| `SlidingRank.Core` | `OptimizedSlidingEngine`, `SlidingEngine<TIn,TOut>` | Sliding‑block evaluation engine with precomputed divisors |
| `SlidingRank.Numeric` | `IntegerDecomposer`, `FloatDecomposer` | Allocation‑free digit decomposition into spans |
| `SlidingRank.FastOps` | `AdaptiveBlockSelector`, `BlockTableGenerator`, `PowTables`, `FastPow10Dividers` | Cache‑pressure‑aware block sizing and precomputed tables |
| `SlidingRank.FastOps` | `FastDivisorI32/I64/U32/U64`, `FastDivisorSetI32/I64`, `FastDecimalOps` | Reciprocal (Barrett‑style) division for runtime divisors |
| `SlidingRank.FastOps` | `EmbeddingMatrix`, `EmbeddingSearch`, `EmbeddingKnnSearch`, `EmbeddingAnnSearch`, `RandomHyperplaneLshIndex` | Dense embeddings + exact/kNN/ANN search |
| `SlidingRank.FastOps` | `SimdFloatMath`, `SimdFloatDistance`, `SimdAccumulate`, `SimdOps`, `SimdVectorNormalize`, `SimdDistance` | SIMD dot/L2/cosine/sum/normalize |
| `SlidingRank.FastOps` | `Utf8LineReader`, `Utf8CsvFastNoQuotes`, `Utf8CsvParser`, `Utf8NumberParser`, `Utf8FloatParser`, `HiggsFastBatchLoader` | Streaming zero‑alloc UTF‑8 & CSV ingestion |
| `SlidingRank.FastOps` | `AsciiTables`, `AsciiStringOps`, `BitTricks`, `BytePopCount`, `SpanTokenizer`, `Utf8Tokenizer` | Low‑level byte/char utilities |
| `SlidingRank.FastCalc` | `FastCalc4`, `FastCalcN`, `FastCalcMath`, quantizer training & cache | Compiled expression evaluator (interpreter + IL backend) with memoization |
| `SlidingRank.ML` | `SlidingML`, `SlidingClassifier`, `SlidingLookupModel{Float,Double}`, `LshIndex`, `SlidingProjectedEnsembleModelFloat` | Quantized lookup + kNN multiclass/binary classifier with probabilities |
| `SlidingRank.ML.Evaluation` | `BinaryMetricsEx`, `SlidingBatchEvaluator` | AUC, accuracy, macro‑accuracy, best‑threshold |
| `SlidingRank.Crypto` | `FastCrc32`, `ConstantTime`, `SlidingCrypto` | Slicing‑by‑8 CRC32, constant‑time compare |
| `SlidingRank.Decision` | `ElectricInvariantDecisionEngine`, `DecisionGraphBuilder` | Budget‑constrained online selection with graph propagation |
| `SlidingRank.Persistence` | `TableStorage` | JSON/binary table persistence and file‑mapped tables |

---

## Quick Start

```csharp
using SlidingRank.FastOps;

// 1) Sum of squares of digits over a large array — sliding 4-digit blocks.
var table = BlockTableGenerator.GenerateSumOfSquaresTable(@base: 10, blockSize: 4);
long total = 0;
foreach (int x in numbers)
{
    int n = x, sum = 0;
    while (n > 0) { sum += table[n % 10000]; n /= 10000; }
    total += sum;
}

// 2) Approximate nearest neighbor over 50k × 128-dim embeddings.
var db = new EmbeddingMatrix(flatData, count: 50_000, dim: 128);
EmbeddingPreprocessing.NormalizeRowsL2InPlace(db);

var index = new RandomHyperplaneLshIndex(db,
    new EmbeddingLshConfig(Bands: 24, BitsPerBand: 12, MaxCandidates: 2000, Seed: 1));
index.Build();

int best = EmbeddingAnnSearch.NearestByDot(db, index, queryNormalized);
```

---

## User Guide (Wiki)

### 1. Sliding‑block numeric evaluation

The core idea: instead of processing a number one digit at a time, process it in **blocks of `k` digits** using a precomputed lookup table of size `base^k`. This turns `k` scalar operations per block into a single table read, drastically reducing the number of divisions and multiplications.

```csharp
using SlidingRank.FastOps;
using SlidingRank.Core;

// Precompute block tables once (reuse across your whole process).
int[] table4 = BlockTableGenerator.GenerateSumOfSquaresTable(@base: 10, blockSize: 4);

long SumOfDigitSquares(int[] numbers)
{
    long total = 0;
    foreach (int x in numbers)
    {
        int n = x, sum = 0;
        while (n > 0)
        {
            sum += table4[n % 10_000];   // one table hit handles 4 digits
            n /= 10_000;
        }
        total += sum;
    }
    return total;
}
```

Or use the ready‑made engine, which precomputes the divisor to avoid `Math.Pow` in the loop:

```csharp
var engine = new OptimizedSlidingEngine(blockSize: 4, @base: 10);
int result = engine.SumOfSquares(1234567);
int digits = engine.SumOfDigits(1234567);
```

> **Rule of thumb:** larger blocks = fewer iterations but larger tables. Block size 4 (a 10,000‑entry `int[]` ≈ 40 KB) fits comfortably in L1/L2 and is the sweet spot on most CPUs — see the [benchmarks](#results--interpretation).

### 2. Adaptive block sizing

`AdaptiveBlockSelector` chooses the block size by modeling **cache pressure** (L1/L2/L3 penalties) against **iteration count** for your actual data distribution:

```csharp
int blockSize = AdaptiveBlockSelector.SelectBlockSize(
    numbers, @base: 10,
    maxTableSize: 1_000_000,
    minBlock: 2, maxBlock: 6,
    cacheL1Bytes: 64 * 1024,
    cacheL2Bytes: 512 * 1024,
    cacheL3Bytes: 8 * 1024 * 1024,
    l1Penalty: 0.15, l2Penalty: 0.25, l3Penalty: 0.35);

int[] table = BlockTableGenerator.GenerateSumOfSquaresTable(10, blockSize);
int divisor = BlockTableGenerator.PowInt(10, blockSize);
```

### 3. Zero‑allocation integer decomposition

`IntegerDecomposer.DecomposeToSpan` writes digits into a caller‑supplied span — no `IEnumerable`, no boxing, no GC:

```csharp
using SlidingRank.Numeric;

var decomposer = new IntegerDecomposer(@base: 10);

Span<int> digits = stackalloc int[10];
int count = decomposer.DecomposeToSpan(12345, digits);   // zero allocations
// digits[0..count) == 5,4,3,2,1  (least significant first)
```

The legacy `Decompose(int)` iterator remains available for convenience but allocates `RankBlock` objects — prefer the span API on hot paths.

### 4. Fast integer division (constant & runtime divisors)

`FastDivisor*` precomputes a reciprocal once and replaces division with multiply‑and‑shift plus a tiny correction. It handles **signed truncation toward zero** exactly like C#, with a power‑of‑two fast path.

```csharp
using SlidingRank.FastOps;

var div = new FastDivisorI32(456);       // build once
foreach (int x in data)
{
    var (q, r) = div.DivRem(x);          // reuse in the loop
    // ...
}

// Base-10 helpers backed by precomputed 10^k dividers:
int digits = FastDecimalOps.DigitCount(123456);     // 6
var (hi, lo) = FastDecimalOps.SplitByPow10(123456, k: 3);  // (123, 456)

// A set of fixed divisors (faster than a dictionary for small N):
var set = new FastDivisorSetI32(7, 13, 456, 10_000);
long m = set.Mod(99999, 456);
```

> **Important:** use `FastDivisor` for divisors that are **not** compile‑time constants (config‑driven, per‑request, computed at runtime). For literal constants the JIT already emits optimal magic‑number division — see the [honest note in the benchmarks](#when-each-primitive-wins-and-when-it-does-not).

### 5. Embeddings: exact search, kNN and ANN (LSH + rerank)

SlidingRank stores embeddings in a **flat, cache‑friendly `EmbeddingMatrix`** (`N × Dim` contiguous floats) and offers three search tiers.

```csharp
using SlidingRank.FastOps;

// Build and normalize the database (cosine == dot after L2 normalization).
var db = new EmbeddingMatrix(flat, count: 50_000, dim: 128);
EmbeddingPreprocessing.NormalizeRowsL2InPlace(db);

// --- Exact (ground truth) ---
int nnExact = EmbeddingSearch.Nearest(db, query, EmbeddingMetric.Dot);

Span<int> idx = stackalloc int[10];
Span<float> score = stackalloc float[10];
EmbeddingSearch.TopK(db, query, EmbeddingMetric.Cosine, k: 10, idx, score);

// --- ANN: Random-Hyperplane LSH candidates + exact rerank ---
var cfg = new EmbeddingLshConfig(Bands: 24, BitsPerBand: 12, MaxCandidates: 2000, Seed: 1);
var index = new RandomHyperplaneLshIndex(db, cfg);
index.Build();

int nnApprox = EmbeddingAnnSearch.NearestByDot(db, index, query);   // no per-call alloc

Span<int> topIdx = stackalloc int[10];
Span<float> topScore = stackalloc float[10];
int got = EmbeddingAnnSearch.TopKByDot(db, index, query, k: 10, topIdx, topScore);
```

**Batch & no‑allocation output** — results are written into caller buffers; candidate dedup uses an epoch marker instead of clearing arrays per query:

```csharp
Span<int> results = stackalloc int[queries.Length];
SlidingRank.FastOps.EmbeddingAnnSearchEx.NearestByDotBatchNoAlloc(
    db, index, queries.AsSpan(), results);
```

For raw `float[][]` collections (no flat matrix) use `EmbeddingKnnSearch.NearestByL2Squared` / `TopKByL2Squared`.

> LSH parameters: more **bands** → higher recall (more candidate buckets unioned); more **bits per band** → more selective buckets (fewer false candidates). `MaxCandidates` caps the rerank cost. Tune recall/latency with a held‑out query set against `EmbeddingSearch.Nearest` as ground truth.

### 6. SIMD vector math

`SimdFloatMath` / `SimdFloatDistance` auto‑use `Vector<T>` (AVX2/AVX‑512 where available) and fall back to scalar tails:

```csharp
float dot  = SimdFloatMath.Dot(a, b);
float l2sq = SimdFloatMath.L2Squared(a, b);
float cos  = SimdFloatMath.CosineSimilarity(a, b);

SimdVectorNormalize.NormalizeL2InPlace(vector);

int sum = SimdAccumulate.Sum(intSpan);   // AVX2-accelerated integer reduction
```

### 7. Zero‑allocation UTF‑8 / CSV ingestion

`Utf8LineReader` streams lines from any `Stream` (including `GZipStream`) reusing a pooled buffer; `Utf8CsvFastNoQuotes` parses delimiter‑separated numeric rows directly from UTF‑8 bytes with **no intermediate strings**.

```csharp
using SlidingRank.FastOps;

using var fs = File.OpenRead("data.csv");
using var reader = new Utf8LineReader(fs, bufferSize: 128 * 1024, maxLineBytes: 1 << 20);

Span<float> features = stackalloc float[28];
while (reader.ReadLine(out ReadOnlySpan<byte> line))
{
    if (line.Length == 0) continue;
    if (Utf8CsvFastNoQuotes.TryParseLabelAndFeaturesSingle(
            line, featuresCount: 28, features, out int label01, delimiter: (byte)','))
    {
        // consume label01 + features with zero allocations
    }
}
```

Full‑featured quoted‑CSV parsing (escapes, embedded newlines) is available through `Utf8CsvParser` + `Utf8CsvRowReader`, and the ready‑made `HiggsFastBatchLoader` loads CSV/GZip straight into a flat `HiggsBatch` using `ArrayPool`.

Low‑level primitives `Utf8NumberParser` and `Utf8FloatParser` provide allocation‑free `TryParse*` (full‑span and prefix modes) for integers and floats directly from byte spans.

### 8. FastCalc: a compiled expression engine

`FastCalc` compiles a C# `Expression` once into compact bytecode, then evaluates it either with a tight interpreter or a **dynamically emitted IL delegate**. Optional **fast‑math tables** (sin/cos/exp/log) and a **quantized memoization cache** accelerate workloads dominated by transcendental functions or with repeated inputs.

```csharp
using SlidingRank.FastCalc;

// 4-variable form (f, r, t, er):
var calc = FastCalc4.Compile(
    v => v.F + v.R * 3.0 - v.T / 456.0 + FastCalcMath.Cos(v.Er),
    new FastCalcOptions { UseFastMathTables = true, EnableCache = false });

double y = calc.Eval(f, r, t, er);

// N-variable form with an IL backend and batched flat evaluation:
System.Linq.Expressions.Expression<Func<double[], double>> expr =
    x => x[0] + x[1] * 3.0 - x[2] / 456.0 + FastCalcMath.Cos(x[3]);

var nIl = FastCalcN.Compile(expr,
    new FastCalcNOptions { EnableIl = true, UseFastMathTables = true });

double[] dst = new double[rows];
nIl.EvalBatchFlat(flat, rows, varCount: 4, dst, parallel: false, maxDegreeOfParallelism: 1);
```

**Caching with learned ranges** — train quantization ranges on your data, then memoize evaluations:

```csharp
var ranges = FastCalcQuantizerTraining.TrainRangesFromMemory(
    f, r, t, er, mode: FastCalcRangeFitMode.MeanStdClip, clipZ: 5.0);

var opt = FastCalcQuantizerTraining.WithTrainedRanges(
    new FastCalcOptions { UseFastMathTables = true, EnableCache = true, QuantBitsPerVar = 12 },
    ranges, enableCache: true);

var cached = FastCalc4.Compile(expr4, opt);
FastCalcQuantizerTraining.WarmupCache(cached, f, r, t, er, maxItems: 50_000, sampleStride: 3);
```

> **Supported operators:** `+ - *`, `/const`, unary negate, `Abs/Min/Max/Clamp`, `Sin/Cos/Exp/Log`. Division is only supported by a constant (folded into a reciprocal multiply). See [when FastCalc wins](#when-each-primitive-wins-and-when-it-does-not).

### 9. SlidingRank.ML: lookup + kNN classifier

The ML layer quantizes feature vectors into integer buckets, stores a **hash‑keyed lookup table** of majority labels, and falls back to **LSH‑indexed kNN** for unseen buckets. It supports `float[]` and `double[]` inputs, variable feature length, class weighting, calibrated probabilities and JSON persistence.

```csharp
using SlidingRank.ML;

// Preset builders:
var model = SlidingML.Balanced()            // or FastEdge() / HighAccuracy()
    .WithInputType(SlidingInputType.Float)
    .WithExpectedFeatureCount(8)
    .WithClassWeighting(SlidingClassWeightingMode.Balanced)
    .BuildFloat();

model.TrainParallel(trainingData);          // IEnumerable<(float[] Features, int Label)>

int label = model.Predict(features);
bool hit = model.TryPredictFast(features, out int fastLabel);   // table-only, no kNN

int[] predictions = model.PredictBatch(queries, useFastFirst: true,
                                        parallel: true, maxDegreeOfParallelism: 8);

SlidingBatchMetrics m = model.EvaluateBatch(queries, trueLabels);
Console.WriteLine(m);   // Accuracy, MacroAccuracy, per-class recall

model.Save("model.json");
var loaded = SlidingML.LoadFloat("model.json");
```

**Calibrated probabilities** (high‑quality KNN/LSH blend with Beta smoothing toward the base rate):

```csharp
double p = ((SlidingLookupModelFloat)model).PredictProbabilityBinaryHQ(
    features, positiveLabel: 1, baseRate: 0.5,
    new SlidingProbabilityOptions { K = 32, Sigma = 16.0, PriorStrength = 6.0 });
```

The lower‑level `SlidingClassifier` (string labels) and a projected‑random‑feature ensemble (`SlidingProjectedEnsembleModelFloat`, binary‑serializable) are also available for higher‑dimensional problems.

### 10. Decision engine, CRC32 and persistence

```csharp
// Slicing-by-8 CRC32 (IEEE), incremental append supported:
uint crc = SlidingRank.Crypto.FastCrc32.Compute(bytes);
bool equal = SlidingRank.Crypto.ConstantTime.Equals(a, b);   // timing-safe compare

// Budget-constrained online selection with graph propagation:
var engine = new SlidingRank.Decision.ElectricInvariantDecisionEngine(
    new SlidingRank.Decision.ElectricPolicyOptions { EnableSCI = true });
var result = engine.Run(scenario, seed: 1, maxChecks: 50_000);

// Table persistence:
SlidingRank.Persistence.TableStorage.SaveBinary(table, "table.bin");
```

---

## Benchmarks

All numbers below were produced with **[BenchmarkDotNet](https://benchmarkdotnet.org/)**, which handles warmup, JIT settling, isolation per benchmark process, and statistical reporting. The full harness (`SlidingRank.Benchmarks`) ships separately from the package.

### Environment

```
BenchmarkDotNet v0.15.8, Windows 11 (10.0.26200.7705 / 25H2)
11th Gen Intel Core i5-11400F @ 2.60GHz, 1 CPU, 12 logical / 6 physical cores
.NET SDK 10.0.102
  [Host]     : .NET 8.0.23, X64 RyuJIT x86-64-v4
  Job        : .NET 8.0.23, X64 RyuJIT x86-64-v4
Job config   : LaunchCount=1  WarmupCount=1  IterationCount=3
Diagnosers   : MemoryDiagnoser (Gen0/1/2 + Allocated), RankColumn, Min/Max
```

### How the benchmarks were run

The benchmark project registers a fast job (fewer iterations to keep the large suite tractable) and exports both CSV and GitHub‑flavored Markdown:

```csharp
var job = Job.Default
    .WithLaunchCount(1)
    .WithWarmupCount(1)
    .WithIterationCount(3);

var config = ManualConfig.Create(DefaultConfig.Instance)
    .AddJob(job)
    .AddColumn(StatisticColumn.Mean, StatisticColumn.Min, StatisticColumn.Max,
               StatisticColumn.Median, StatisticColumn.StdDev)
    .AddExporter(CsvExporter.Default, MarkdownExporter.GitHub)
    .WithOptions(ConfigOptions.JoinSummary)
    .WithArtifactsPath(resultsDir)
    .AddValidator(JitOptimizationsValidator.DontFailOnError);

BenchmarkSwitcher
    .FromTypes(new[]
    {
        typeof(OptimizedSlidingRankBenchmark), typeof(MemoryBenchmark), typeof(MLBenchmarks),
        typeof(FastIntegerMathBenchmarks),     typeof(EmbeddingBenchmarks),
        typeof(Utf8IngestionBenchmarks),       typeof(FastCalcBenchmarks), typeof(FastCalcNBenchmarks),
    })
    .Run(args, config);
```

To reproduce:

```bash
dotnet run -c Release --project SlidingRank.Benchmarks -- --filter *
```

Each benchmark uses a fixed `Random(seed)` so inputs are deterministic across runs. Baselines are the idiomatic .NET implementation; ratios are reported relative to that baseline.

### Results & interpretation

#### Sliding blocks — sum of digit squares (`N` numbers)

| Method | N | Mean | Ratio | Alloc |
|---|---:|---:|---:|---:|
| Baseline (digit‑by‑digit) | 1,000,000 | 12.68 ms | 1.00 | — |
| Digit‑squares table | 1,000,000 | 11.11 ms | 0.88 | — |
| **Sliding 2‑digit blocks** | 1,000,000 | 6.25 ms | 0.49 | — |
| **Sliding 3‑digit blocks** | 1,000,000 | 4.92 ms | 0.39 | — |
| **Sliding 4‑digit blocks** | 1,000,000 | **2.91 ms** | **0.23** | — |
| Auto block size | 1,000,000 | 5.85 ms | 0.46 | — |
| Baseline | 5,000,000 | 73.91 ms | 1.00 | — |
| **Sliding 4‑digit blocks** | 5,000,000 | **32.66 ms** | **0.44** | — |

➡️ **Up to ~4.3× faster** at 1M, ~2.3× at 5M, with **zero allocations**. The 4‑digit table (≈40 KB) stays cache‑resident; larger blocks start paying L2/L3 penalties, which is exactly what `AdaptiveBlockSelector` models.

#### Allocation elimination — integer decomposition

| Method | Count | Mean | Allocated |
|---|---:|---:|---:|
| `Decompose` (iterator) | 1,000 | 30,672 ns | 56,000 B |
| **`DecomposeToSpan`** | 1,000 | **19,409 ns** | **0 B** |
| `Decompose` (iterator) | 10,000 | 302,014 ns | 560,000 B |
| **`DecomposeToSpan`** | 10,000 | **195,181 ns** | **0 B** |

➡️ **~1.55× faster and 100% allocation‑free**, eliminating a direct GC‑pressure source in hot loops.

#### Tabular ML inference — SlidingRank vs ML.NET

| Method | Train / Query / Feat | Mean | Ratio | Allocated |
|---|---|---:|---:|---:|
| **SlidingRank `TryPredictFast` batch** | 10k / 5k / 8 | **165.7 µs** | **1.00** | **0 B** |
| ML.NET SDCA batch | 10k / 5k / 8 | 1,338 µs | 8.08 | 571,758 B |

➡️ For low‑dimensional quantizable inference, SlidingRank is **~8× faster with zero allocations** against an ML.NET `SdcaLogisticRegression` pipeline (which must materialize row objects and run transforms). The models solve different problems — this is a throughput comparison for the lookup use case, not a statement about model expressiveness.

#### Embeddings — ANN (LSH + rerank) vs exact

| Method | DbN | Dim | Mean | Ratio |
|---|---:|---:|---:|---:|
| Exact nearest (dot) | 10,000 | 128 | 259.5 µs | 1.00 |
| ANN LSH + rerank | 10,000 | 128 | 66.3 µs | 0.26 |
| **ANN LSH + rerank (no‑alloc)** | 10,000 | 128 | **39.1 µs** | **0.15** |
| Exact nearest (dot) | 50,000 | 128 | 3,662 µs | 1.00 |
| ANN LSH + rerank | 50,000 | 128 | 220.9 µs | 0.06 |
| **ANN LSH + rerank (no‑alloc)** | 50,000 | 128 | **56.1 µs** | **0.02** |

➡️ **~6.6× faster at 10k, ~65× faster at 50k** with the no‑allocation batch path — and the speedup **grows with database size** because exact search is O(N·D) while LSH keeps the rerank set bounded by `MaxCandidates`. (Recall is tunable via bands/bits — validate against the exact baseline for your data.)

#### UTF‑8 / CSV ingestion (20,000 rows × 29 columns)

| Method | Mean | Ratio | Allocated |
|---|---:|---:|---:|
| `string.Split` baseline | 87.9 ms | 1.00 | 54.2 MB |
| **`Utf8LineReader` + fast parse** | **28.4 ms** | **0.32** | **128 B** |
| `Utf8LineReader` + GZip + fast parse | 44.1 ms | 0.50 | 384 B |

➡️ **~3.1× faster and effectively allocation‑free** (128 B total vs 54 MB) — and it can decompress GZip on the fly at ~2× the uncompressed baseline’s speed while still allocating almost nothing.

#### FastCalc — compiled expression evaluation (per op)

| Method | Mean | Ratio |
|---|---:|---:|
| Baseline direct math | 12.45 ns | 1.00 |
| FastCalc4 (no cache) | 48.27 ns | 3.88 |
| FastCalc4 (cache) | 45.59 ns | 3.66 |
| Baseline direct math (flat) | 15.96 ns | 1.00 |
| **FastCalcN IL (batch flat)** | 28.08 ns | 1.76 |
| FastCalcN interpreter (batch flat) | 54.53 ns | 3.42 |

➡️ **Honest result:** for a *trivial, statically known* expression the JIT’s inlined native code is unbeatable, so FastCalc adds overhead. The important takeaways are: (1) the **IL backend is ~1.9× faster than the interpreter**, and (2) FastCalc is designed for cases the baseline cannot cover — **expressions assembled at runtime**, transcendental‑heavy formulas accelerated by fast‑math tables, or high‑repeat inputs served from the quantized cache. Use it where the expression is dynamic or the math is expensive, not for a single `a + b*3`.

### When each primitive wins (and when it does not)

| Primitive | Use it when… | Don’t expect a win when… |
|---|---|---|
| Sliding blocks | processing many integers digit‑wise (checksums, scoring, feature hashing) | one‑off scalar math |
| `DecomposeToSpan` | hot loops with GC pressure | you already avoid allocations |
| `FastDivisorI32/I64` | the **divisor is a runtime value** reused across many operations | the divisor is a compile‑time literal (JIT already optimizes it — as the micro‑benchmark honestly shows) |
| ANN (LSH + rerank) | N ≥ ~10k and approximate top‑1/top‑K is acceptable | tiny datasets or when exact recall is mandatory without tuning |
| UTF‑8 ingestion | parsing large numeric CSV/streams | small files where simplicity matters more |
| FastCalc | dynamic expressions, transcendental‑heavy math, high input repetition + cache | trivial static arithmetic |
| ML lookup/kNN | low‑dimensional, quantizable tabular inference at high QPS | high‑dimensional dense problems needing a trained linear/NN model |

---

## Where SlidingRank is used

SlidingRank powers the performance‑critical cores of several published .NET libraries:

<table>
  <thead>
    <tr><th align="left">Package</th><th align="left">Description</th><th align="right">Downloads</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>📦 <a href="https://www.nuget.org/packages/VectorRAG.Net/"><b>VectorRAG.Net</b></a></td>
      <td>High‑performance .NET vector database for RAG — ANN (LSH + rerank), chunking, metadata, persistence, search.</td>
      <td align="right"><b>39.9M</b></td>
    </tr>
    <tr>
      <td>🎮 <a href="https://www.nuget.org/packages/GameAI.Net/"><b>GameAI.Net</b></a></td>
      <td>Embedded real‑time AI compute for games — fast behavior ticking, SIMD utility scoring, sparse influence graphs, quota crowd selection.</td>
      <td align="right"><b>2.2M</b></td>
    </tr>
    <tr>
      <td>📈 <a href="https://www.nuget.org/packages/QuantCore.Net/"><b>QuantCore.Net</b></a></td>
      <td>Quantitative finance compute core — Black‑Scholes batch pricing, Greeks, Monte Carlo, VaR/ES, SIMD factor‑model PnL.</td>
      <td align="right"><b>325.1K</b></td>
    </tr>
    <tr>
      <td>⏱️ <a href="https://www.nuget.org/packages/GameBudget.Net/"><b>GameBudget.Net</b></a></td>
      <td>Zero‑allocation frame‑budget scheduling — SIMD scoring + Top‑K and per‑group quota selection for games and servers.</td>
      <td align="right"><b>322.2K</b></td>
    </tr>
  </tbody>
</table>

> The common thread across these consumers — vector RAG retrieval, real‑time game AI, quantitative pricing and frame‑budget scheduling — is exactly what SlidingRank optimizes: **SIMD math, ANN search, Top‑K selection and zero‑allocation hot paths.**

---

## Application domains

- **Retrieval‑Augmented Generation (RAG) & semantic search** — `EmbeddingMatrix` + `RandomHyperplaneLshIndex` + exact rerank for scalable nearest‑neighbor retrieval.
- **Real‑time game AI** — SIMD utility scoring, Top‑K/quota selection, allocation‑free per‑frame evaluation.
- **Quantitative finance** — batch pricing and risk via SIMD reductions and the FastCalc expression engine.
- **High‑throughput data ingestion / ETL** — streaming UTF‑8 CSV/GZip parsing with near‑zero GC.
- **Edge & tabular ML inference** — quantized lookup + kNN classification with calibrated probabilities.
- **Numeric & cryptographic kernels** — sliding‑block digit math, CRC32, constant‑time comparisons, bit tricks.

---

## Design principles

- **Zero‑allocation hot paths** — `Span<T>`, `stackalloc`, `ArrayPool<T>`, flat contiguous buffers, epoch‑based candidate dedup.
- **Cache‑awareness** — block sizes and table footprints are modeled against L1/L2/L3 budgets.
- **SIMD by default** — `Vector<T>` with AVX2 specializations and correct scalar tails.
- **Determinism** — stable, seeded results; no hidden global state on the hot path.
- **Honest performance** — benchmarks include cases where the primitive does *not* win (constant‑divisor division, trivial FastCalc expressions), so you can choose correctly.

---

## Compatibility & requirements

- **.NET 8.0** (`net8.0`), nullable reference types enabled.
- x64 with `Vector<T>` hardware acceleration recommended (AVX2 preferred); scalar fallbacks keep correctness on any CPU.
- No required third‑party runtime dependencies in the core library.

---

## License

SlidingRank is distributed under a **custom commercial / embedded‑only license** (`LICENSE.txt` packaged with the NuGet package). Review the bundled license before use in your project. For licensing inquiries, contact the author.

**Author:** Arkhipov Vladimir · **Package:** [`SlidingRank`](https://www.nuget.org/packages/SlidingRank/) · **Version:** 1.1.8
