using SlidingRank.FastOps;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;

namespace SlidingRank.ML
{
    // Требуется:базовый класс объявлен как "public sealed partial class SlidingLookupModelFloat"
    public sealed partial class SlidingLookupModelFloat
    {
        public int[] PredictBatchMulticlassHQ(
        float[][] features,
        int[] labelSet,
        SlidingProbabilityOptions? options = null,
        bool parallel = false,
        int maxDegreeOfParallelism = 1)
        {
            if (features == null) throw new ArgumentNullException(nameof(features));
            if (labelSet == null) throw new ArgumentNullException(nameof(labelSet));
            if (labelSet.Length == 0) throw new ArgumentException("labelSet must be non-empty.", nameof(labelSet));

            options ??= new SlidingProbabilityOptions();
            options.Validate();

            // label -> 0..L-1
            var labelToIndex = new Dictionary<int, int>(labelSet.Length);
            for (int i = 0; i < labelSet.Length; i++)
                labelToIndex[labelSet[i]] = i;

            int L = labelSet.Length;
            int K = Math.Max(1, options.K);

            int[] predicted = new int[features.Length];
            int maxLen = GetMaxFeatureLength(features);

            if (!parallel || features.Length == 0)
            {
                using var local = new LocalState(labelCount: L, k: K, maxFeatureLen: maxLen);

                for (int i = 0; i < features.Length; i++)
                    predicted[i] = PredictOne(features[i], labelSet, labelToIndex, options, local);

                return predicted;
            }

            var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism) };

            Parallel.For(
            0, features.Length,
            po,
            () => new LocalState(labelCount: L, k: K, maxFeatureLen: maxLen),
            (i, _, local) =>
            {
                predicted[i] = PredictOne(features[i], labelSet, labelToIndex, options, local);
                return local;
            },
            local => local.Dispose());

            return predicted;
        }

        private int PredictOne(
        float[]? x,
        int[] labelSet,
        Dictionary<int, int> labelToIndex,
        SlidingProbabilityOptions opt,
        LocalState local)
        {
            if (x == null) return FallbackLabel;

            if (ExpectedFeatureCount.HasValue && ExpectedFeatureCount.Value != x.Length)
                return FallbackLabel;

            if (!_lengthData.TryGetValue(x.Length, out var ld))
                return FallbackLabel;

            // ensure q buffer
            if (local.QBuf.Length < x.Length)
            {
                ArrayPool<int>.Shared.Return(local.QBuf);
                local.QBuf = ArrayPool<int>.Shared.Rent(x.Length);
            }

            Span<int> q = local.QBuf.AsSpan(0, x.Length);
            ld.QuantizeToSpan(x, q);

            // Use only first L slots (arrays from pool can be bigger)
            var scoreTable = local.ScoreTable.AsSpan(0, local.LabelCount);
            var scoreKnn = local.ScoreKnn.AsSpan(0, local.LabelCount);
            var scoreFinal = local.ScoreFinal.AsSpan(0, local.LabelCount);

            scoreTable.Clear();
            scoreKnn.Clear();
            scoreFinal.Clear();

            bool hasTable = ld.TryFillTableScores(q, labelSet, opt, scoreTable, out int tableSupport);
            bool hasKnn = ld.TryFillKnnScores(q, labelSet, labelToIndex, opt, local, scoreKnn, out int usedK);

            if (!hasTable && !hasKnn)
                return FallbackLabel;

            if (hasTable && hasKnn && opt.BlendTableAndKnnWhenTableHit)
            {
                double knnEff = opt.KnnBlendStrength * Math.Max(1, usedK);
                double denom = tableSupport + knnEff;
                if (denom <= 0) denom = 1;

                for (int i = 0; i < scoreFinal.Length; i++)
                    scoreFinal[i] = (scoreTable[i] * tableSupport + scoreKnn[i] * knnEff) / denom;
            }
            else if (hasTable)
            {
                scoreTable.CopyTo(scoreFinal);
            }
            else
            {
                scoreKnn.CopyTo(scoreFinal);
            }

            // argmax over L only
            int bestIdx = 0;
            double best = scoreFinal[0];
            for (int i = 1; i < scoreFinal.Length; i++)
            {
                double v = scoreFinal[i];
                if (v > best) { best = v; bestIdx = i; }
            }

            return labelSet[bestIdx];
        }

        

        internal sealed class LocalState : IDisposable
        {
            public int LabelCount { get; }

            public int[] QBuf;

            // arrays from pool (may be larger than LabelCount)
            public double[] ScoreTable;
            public double[] ScoreKnn;
            public double[] ScoreFinal;

            // top-K buffers
            public int[] TopD2;
            public int[] TopLabelIndex;

            public LocalState(int labelCount, int k, int maxFeatureLen)
            {
                LabelCount = labelCount;

                QBuf = ArrayPool<int>.Shared.Rent(maxFeatureLen);

                ScoreTable = ArrayPool<double>.Shared.Rent(labelCount);
                ScoreKnn = ArrayPool<double>.Shared.Rent(labelCount);
                ScoreFinal = ArrayPool<double>.Shared.Rent(labelCount);

                TopD2 = ArrayPool<int>.Shared.Rent(k);
                TopLabelIndex = ArrayPool<int>.Shared.Rent(k);
            }

            public void Dispose()
            {
                ArrayPool<int>.Shared.Return(QBuf);
                ArrayPool<double>.Shared.Return(ScoreTable);
                ArrayPool<double>.Shared.Return(ScoreKnn);
                ArrayPool<double>.Shared.Return(ScoreFinal);
                ArrayPool<int>.Shared.Return(TopD2);
                ArrayPool<int>.Shared.Return(TopLabelIndex);
            }
        }

        // ============================
        // partial nested class
        // ============================
        internal sealed partial class LengthDataFloat
        {
            private Dictionary<int, double>? _priorCache;
            private readonly object _priorLock = new object();

            private void EnsurePriors()
            {
                if (_priorCache != null) return;

                lock (_priorLock)
                {
                    if (_priorCache != null) return;

                    var counts = new Dictionary<int, int>();
                    for (int i = 0; i < Labels.Count; i++)
                    {
                        int lab = Labels[i];
                        if (counts.TryGetValue(lab, out int c)) counts[lab] = c + 1;
                        else counts[lab] = 1;
                    }

                    int total = Labels.Count;
                    var pri = new Dictionary<int, double>(counts.Count);

                    if (total > 0)
                    {
                        foreach (var kv in counts)
                            pri[kv.Key] = (double)kv.Value / total;
                    }

                    _priorCache = pri;
                }
            }

            private double GetPrior(int label)
            {
                EnsurePriors();
                return _priorCache != null && _priorCache.TryGetValue(label, out var p) ? p : 0.0;
            }

            internal bool TryFillTableScores(
            ReadOnlySpan<int> q,
            int[] labelSet,
            SlidingProbabilityOptions opt,
            Span<double> outScores,
            out int support)
            {
                support = 0;

                ulong key = HashKey(q);
                if (!LabelCounts.TryGetValue(key, out var counts) || counts == null || counts.Count == 0)
                    return false;

                int total = 0;
                foreach (var kv in counts) total += kv.Value;
                if (total <= 0) return false;

                support = total;

                // Dirichlet smoothing with class priors
                double alpha = opt.PriorStrength;

                for (int i = 0; i < labelSet.Length; i++)
                {
                    int lab = labelSet[i];
                    int c = counts.TryGetValue(lab, out int cc) ? cc : 0;

                    double prior = GetPrior(lab);
                    outScores[i] = (c + alpha * prior) / (total + alpha);
                }

                return true;
            }

            internal bool TryFillKnnScores(
 ReadOnlySpan<int> q,
 int[] labelSet,
 Dictionary<int, int> labelToIndex,
 SlidingProbabilityOptions opt,
 SlidingLookupModelFloat.LocalState local,
 Span<double> outScores,
 out int usedK)
            {
                usedK = 0;

                if (QuantizedFeatures.Count == 0)
                    return false;

                int nAll = QuantizedFeatures.Count;

                int maxCand = opt.MaxCandidatesOverride > 0
                ? opt.MaxCandidatesOverride
                : Math.Max(1, opt.K * 64);

                if (maxCand > nAll) maxCand = nAll;
                if (maxCand <= 0) return false;

                List<int>? candidates = null;
                bool useLsh = opt.UseLshIfAvailable && _lshIndex != null;
                if (useLsh)
                    candidates = _lshIndex!.Query(q, maxCand);

                int take = Math.Min(opt.K, maxCand);
                if (take <= 0) return false;

                // init top buffers
                for (int i = 0; i < take; i++)
                {
                    local.TopD2[i] = int.MaxValue;
                    local.TopLabelIndex[i] = -1;
                }

                int filled = 0;
                uint rng = Hash32(q);

                if (candidates != null && candidates.Count > 0)
                {
                    int count = candidates.Count;
                    if (count > maxCand) count = maxCand;

                    for (int ci = 0; ci < count; ci++)
                    {
                        int id = candidates[ci];
                        var vec = QuantizedFeatures[id];
                        if (vec == null) continue;

                        int label = Labels[id];
                        if (!labelToIndex.TryGetValue(label, out int labIdx))
                            continue;

                        int d2 = SimdDistance.SumSquared(vec, q);

                        if (filled < take)
                        {
                            local.TopD2[filled] = d2;
                            local.TopLabelIndex[filled] = labIdx;
                            filled++;
                            continue;
                        }

                        int worst = 0;
                        int worstD = local.TopD2[0];
                        for (int i = 1; i < take; i++)
                        {
                            int dd = local.TopD2[i];
                            if (dd > worstD) { worstD = dd; worst = i; }
                        }

                        if (d2 < worstD)
                        {
                            local.TopD2[worst] = d2;
                            local.TopLabelIndex[worst] = labIdx;
                        }
                    }
                }
                else
                {
                    // SAFE fallback:random subset,NO full scan
                    for (int t = 0; t < maxCand; t++)
                    {
                        int id = NextIndex(ref rng, nAll);
                        var vec = QuantizedFeatures[id];
                        if (vec == null) continue;

                        int label = Labels[id];
                        if (!labelToIndex.TryGetValue(label, out int labIdx))
                            continue;

                        int d2 = SimdDistance.SumSquared(vec, q);

                        if (filled < take)
                        {
                            local.TopD2[filled] = d2;
                            local.TopLabelIndex[filled] = labIdx;
                            filled++;
                            continue;
                        }

                        int worst = 0;
                        int worstD = local.TopD2[0];
                        for (int i = 1; i < take; i++)
                        {
                            int dd = local.TopD2[i];
                            if (dd > worstD) { worstD = dd; worst = i; }
                        }

                        if (d2 < worstD)
                        {
                            local.TopD2[worst] = d2;
                            local.TopLabelIndex[worst] = labIdx;
                        }
                    }
                }

                if (filled == 0) return false;

                int minD2 = local.TopD2[0];
                for (int i = 1; i < filled; i++)
                    if (local.TopD2[i] < minD2) minD2 = local.TopD2[i];

                double denom2 = 2.0 * opt.Sigma * opt.Sigma;

                double wSum = 0.0;

                for (int i = 0; i < filled; i++)
                {
                    int idx = local.TopLabelIndex[i];
                    if (idx < 0) continue;

                    double w = Math.Exp(-(local.TopD2[i] - minD2) / denom2);
                    outScores[idx] += w;
                    wSum += w;
                }

                if (wSum < opt.MinTotalWeight)
                    return false;

                usedK = filled;

                double alpha = opt.PriorStrength;

                for (int i = 0; i < labelSet.Length; i++)
                {
                    int lab = labelSet[i];
                    double prior = GetPrior(lab);
                    outScores[i] = (outScores[i] + alpha * prior) / (wSum + alpha);
                }

                return true;
            }

        }
    }
}
