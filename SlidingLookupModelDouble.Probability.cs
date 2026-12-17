using System;
using System.Buffers;
using System.Collections.Generic;

namespace SlidingRank.ML
{
    // Требуется:в основном файле изменить класс на "public sealed partial class SlidingLookupModelDouble"
    public sealed partial class SlidingLookupModelDouble
    {
        public bool TryPredictProbabilityFast(
        double[] features,
        int positiveLabel,
        out double probability,
        double laplace = 1.0)
        {
            probability = 0;

            if (features == null)
                return false;

            if (ExpectedFeatureCount.HasValue && ExpectedFeatureCount.Value != features.Length)
                return false;

            if (!_lengthData.TryGetValue(features.Length, out var lengthData))
                return false;

            int[] rented = ArrayPool<int>.Shared.Rent(features.Length);
            try
            {
                Span<int> q = rented.AsSpan(0, features.Length);
                lengthData.QuantizeToSpan(features, q);

                ulong key = HashKey(q);

                if (!lengthData.LabelCounts.TryGetValue(key, out Dictionary<int, int>? counts) || counts == null || counts.Count == 0)
                    return false;

                int total = 0;
                int pos = 0;

                foreach (var kv in counts)
                {
                    total += kv.Value;
                    if (kv.Key == positiveLabel)
                        pos += kv.Value;
                }

                if (total <= 0)
                    return false;

                double denom = total + 2.0 * laplace;
                probability = (pos + laplace) / denom;
                if (probability < 0) probability = 0;
                if (probability > 1) probability = 1;

                return true;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(rented);
            }
        }

        public double PredictProbabilityOrFallback(
        double[] features,
        int positiveLabel,
        double fallbackProbability)
        {
            if (TryPredictProbabilityFast(features, positiveLabel, out var p))
                return p;

            return fallbackProbability;
        }

        public double[] PredictProbabilityBatchOrFallback(
        double[][] features,
        int positiveLabel,
        double fallbackProbability,
        bool parallel = false,
        int maxDegreeOfParallelism = 1)
        {
            if (features == null) throw new ArgumentNullException(nameof(features));

            var probs = new double[features.Length];

            if (!parallel || features.Length == 0)
            {
                for (int i = 0; i < features.Length; i++)
                    probs[i] = PredictProbabilityOrFallback(features[i], positiveLabel, fallbackProbability);

                return probs;
            }

            var options = new System.Threading.Tasks.ParallelOptions
            {
                MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism)
            };

            System.Threading.Tasks.Parallel.For(0, features.Length, options, i =>
            {
                probs[i] = PredictProbabilityOrFallback(features[i], positiveLabel, fallbackProbability);
            });

            return probs;
        }
    }
}
