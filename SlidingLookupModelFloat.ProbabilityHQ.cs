using SlidingRank.FastOps;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.Linq;

namespace SlidingRank.ML
{
    // Требуется:в основном файле "public sealed partial class SlidingLookupModelFloat"
    public sealed partial class SlidingLookupModelFloat
    {
        /// <summary>
        /// Высококачественная вероятность для бинарной задачи:
        /// - если есть exact key -> table probability из LabelCounts
        /// - иначе (или дополнительно) -> KNN probability с LSH кандидатами (если доступно)
        /// - затем Beta-smoothing к baseRate
        /// - опционально blend table+knn при table-hit
        /// </summary>
        public double PredictProbabilityBinaryHQ(
        float[] features,
        int positiveLabel,
        double baseRate,
        SlidingProbabilityOptions? options = null)
        {
            if (features == null) throw new ArgumentNullException(nameof(features));

            if (ExpectedFeatureCount.HasValue && ExpectedFeatureCount.Value != features.Length)
                return Clamp01(baseRate);

            if (!_lengthData.TryGetValue(features.Length, out var ld))
                return Clamp01(baseRate);

            options ??= new SlidingProbabilityOptions();
            options.Validate();

            baseRate = Clamp01(baseRate);

            int[] qBuf = ArrayPool<int>.Shared.Rent(features.Length);
            try
            {
                var q = qBuf.AsSpan(0, features.Length);
                ld.QuantizeToSpan(features, q);

                // 1) table proba (если есть)
                bool hasTable = ld.TryGetTableProbabilityBinary(q, positiveLabel, baseRate, options, out double pTable, out int tableSupport);

                // 2) knn proba (качественный fallback)
                bool hasKnn = ld.TryGetKnnProbabilityBinary(q, positiveLabel, baseRate, options, out double pKnn, out int usedK);

                double p;

                if (hasTable && options.BlendTableAndKnnWhenTableHit && hasKnn)
                {
                    // Blend by "effective observations"
                    // tableSupport ~ реальные наблюдения,knnEffective ~ strength*K
                    double knnEff = options.KnnBlendStrength * Math.Max(1, usedK);
                    double denom = tableSupport + knnEff;

                    if (denom <= 0)
                        p = baseRate;
                    else
                        p = (pTable * tableSupport + pKnn*knnEff) / denom;
                }
                else if (hasTable)
                {
                    p = pTable;
                }
                else if (hasKnn)
                {
                    p = pKnn;
                }
                else
                {
                    p = baseRate;
                }

                // 3) Beta smoothing к baseRate (важно для калибровки)
                p = BetaSmoothToBaseRate(p, baseRate, options.PriorStrength);

                return Clamp01(p);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(qBuf);
            }
        }

        public double[] PredictProbabilityBinaryBatchHQ(
        float[][] features,
        int positiveLabel,
        double baseRate,
        SlidingProbabilityOptions? options = null,
        bool parallel = false,
        int maxDegreeOfParallelism = 1)
        {
            if (features == null) throw new ArgumentNullException(nameof(features));
            options ??= new SlidingProbabilityOptions();
            options.Validate();

            var probs = new double[features.Length];
            baseRate = Clamp01(baseRate);

            if (!parallel || features.Length == 0)
            {
                for (int i = 0; i < features.Length; i++)
                    probs[i] = PredictProbabilityBinaryHQ(features[i], positiveLabel, baseRate, options);

                return probs;
            }

            var po = new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism) };
            System.Threading.Tasks.Parallel.For(0, features.Length, po, i =>
            {
                probs[i] = PredictProbabilityBinaryHQ(features[i], positiveLabel, baseRate, options);
            });

            return probs;
        }

        private static double Clamp01(double p) => p < 0 ? 0 : (p > 1 ? 1 : p);

        private static double BetaSmoothToBaseRate(double p, double baseRate, double priorStrength)
        {
            if (priorStrength <= 0) return p;
            // Interpreting p as observation of Bernoulli with pseudo-count prior.
            // Equivalent to mixing with baseRate with weight priorStrength.
            // p' = (pm + baseRatepriorStrength)/(m+priorStrength),choose m=1
            // Here we use m=1 to avoid over-smoothing; you can tune priorStrength.
            double denom = 1.0 + priorStrength;
            return (p * 1.0 + baseRate * priorStrength) / denom;
        }

        // ===== helpers (put inside the same class) =====
        private static uint Hash32(ReadOnlySpan<int> q)
        {
            // FNV-1a 32-bit
            uint h = 2166136261u;
            for (int i = 0; i < q.Length; i++)
            {
                h ^= (uint)q[i];
                h *= 16777619u;
            }
            // avoid zero state for RNG
            return h == 0 ? 1u : h;
        }

        private static uint XorShift32(ref uint s)
        {
            // xorshift32
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            return s;
        }

        private static int NextIndex(ref uint state, int n)
        {
            // n > 0
            return (int)(XorShift32(ref state) % (uint)n);
        }


        // ============================
        // Nested partial:LengthDataFloat
        // ============================
        internal sealed partial class LengthDataFloat
        {
            internal bool TryGetTableProbabilityBinary(
            ReadOnlySpan<int> quantized,
            int positiveLabel,
            double baseRate,
            SlidingProbabilityOptions opt,
            out double p,
            out int support)
            {
                p = 0;
                support = 0;

                ulong key = HashKey(quantized);

                if (!LabelCounts.TryGetValue(key, out var counts) || counts == null || counts.Count == 0)
                    return false;

                int total = 0;
                int pos = 0;

                foreach (var kv in counts)
                {
                    total += kv.Value;
                    if (kv.Key == positiveLabel) pos += kv.Value;
                }

                support = total;
                if (total <= 0) return false;

                // Beta prior around baseRate
                double a = opt.PriorStrength * baseRate;
                double b = opt.PriorStrength * (1.0 - baseRate);

                p = (pos + a) / (total + a + b);
                if (p < 0) p = 0;
                if (p > 1) p = 1;

                return true;
            }

            internal bool TryGetKnnProbabilityBinary(
 ReadOnlySpan<int> quantized,
 int positiveLabel,
 double baseRate,
 SlidingProbabilityOptions opt,
 out double p,
 out int usedK)
            {
                p = 0;
                usedK = 0;

                if (QuantizedFeatures == null || Labels == null || QuantizedFeatures.Count == 0)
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
                {
                    candidates = _lshIndex!.Query(quantized, maxCand);
                }

                int take = Math.Min(opt.K, maxCand);
                if (take <= 0) return false;

                int[] topLabel = ArrayPool<int>.Shared.Rent(take);
                int[] topD2 = ArrayPool<int>.Shared.Rent(take);
                int filled = 0;

                uint rng = Hash32(quantized);

                try
                {
                    // ---- iterate LSH candidates if present,else random subset ----
                    if (candidates != null && candidates.Count > 0)
                    {
                        int count = candidates.Count;
                        if (count > maxCand) count = maxCand;

                        for (int ci = 0; ci < count; ci++)
                        {
                            int id = candidates[ci];
                            var vec = QuantizedFeatures[id];
                            if (vec == null) continue;

                            int d2 = SimdDistance.SumSquared(vec, quantized);

                            if (filled < take)
                            {
                                topD2[filled] = d2;
                                topLabel[filled] = Labels[id];
                                filled++;
                                continue;
                            }

                            int worst = 0;
                            int worstD = topD2[0];
                            for (int i = 1; i < take; i++)
                            {
                                int dd = topD2[i];
                                if (dd > worstD) { worstD = dd; worst = i; }
                            }

                            if (d2 < worstD)
                            {
                                topD2[worst] = d2;
                                topLabel[worst] = Labels[id];
                            }
                        }
                    }
                    else
                    {
                        // SAFE fallback:random subset (with replacement),NO full scan
                        for (int t = 0; t < maxCand; t++)
                        {
                            int id = NextIndex(ref rng, nAll);
                            var vec = QuantizedFeatures[id];
                            if (vec == null) continue;

                            int d2 = SimdDistance.SumSquared(vec, quantized);

                            if (filled < take)
                            {
                                topD2[filled] = d2;
                                topLabel[filled] = Labels[id];
                                filled++;
                                continue;
                            }

                            int worst = 0;
                            int worstD = topD2[0];
                            for (int i = 1; i < take; i++)
                            {
                                int dd = topD2[i];
                                if (dd > worstD) { worstD = dd; worst = i; }
                            }

                            if (d2 < worstD)
                            {
                                topD2[worst] = d2;
                                topLabel[worst] = Labels[id];
                            }
                        }
                    }

                    if (filled == 0) return false;

                    // ---- stable weights ----
                    int minD2 = topD2[0];
                    for (int i = 1; i < filled; i++)
                        if (topD2[i] < minD2) minD2 = topD2[i];

                    double denom2 = 2.0 * opt.Sigma * opt.Sigma;

                    double wSum = 0;
                    double wPos = 0;

                    for (int i = 0; i < filled; i++)
                    {
                        double w = Math.Exp(-(topD2[i] - minD2) / denom2);
                        wSum += w;
                        if (topLabel[i] == positiveLabel) wPos += w;
                    }

                    if (wSum < opt.MinTotalWeight)
                        return false;

                    usedK = filled;

                    double raw = wPos / wSum;

                    double a = opt.PriorStrength * baseRate;
                    double b = opt.PriorStrength * (1.0 - baseRate);

                    double effN = Math.Max(1, filled);
                    double pos = raw * effN;

                    p = (pos + a) / (effN + a + b);
                    if (p < 0) p = 0;
                    if (p > 1) p = 1;

                    return true;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(topLabel);
                    ArrayPool<int>.Shared.Return(topD2);
                }
            }


        }
    }
}