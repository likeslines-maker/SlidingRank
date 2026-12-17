// =========================
// SlidingPredictHeuristics.cs
// Namespace:SlidingRank.ML
// Purpose:Estimate duplication ratio for AUTO mode
// =========================

using System;
using System.Collections.Generic;

namespace SlidingRank.ML
{
    internal static class SlidingPredictHeuristics
    {
        public static double EstimateDupRatioFloat(float[][] features, double step, int sampleSize)
        {
            if (features == null || features.Length == 0)
                return 0.0;

            int n = Math.Min(sampleSize, features.Length);
            var set = new HashSet<ulong>(n);
            var rnd = Random.Shared;

            for (int i = 0; i < n; i++)
            {
                int idx = rnd.Next(features.Length);
                ulong h = HashFloat(features[idx], step);
                set.Add(h);
            }

            double unique = set.Count;
            return 1.0 - (unique / n);
        }

        public static double EstimateDupRatioDouble(double[][] features, double step, int sampleSize)
        {
            if (features == null || features.Length == 0)
                return 0.0;

            int n = Math.Min(sampleSize, features.Length);
            var set = new HashSet<ulong>(n);
            var rnd = Random.Shared;

            for (int i = 0; i < n; i++)
            {
                int idx = rnd.Next(features.Length);
                ulong h = HashDouble(features[idx], step);
                set.Add(h);
            }

            double unique = set.Count;
            return 1.0 - (unique / n);
        }

        private static ulong HashFloat(float[] v, double step)
        {
            ulong h = 14695981039346656037UL;
            unchecked
            {
                for (int i = 0; i < v.Length; i++)
                {
                    int val = step > 0 ? (int)Math.Round(v[i] / step) : BitConverter.SingleToInt32Bits(v[i]);
                    h ^= (uint)val;
                    h *= 1099511628211UL;
                }
            }
            return h;
        }

        private static ulong HashDouble(double[] v, double step)
        {
            ulong h = 14695981039346656037UL;
            unchecked
            {
                for (int i = 0; i < v.Length; i++)
                {
                    long val = step > 0 ? (long)Math.Round(v[i] / step) : BitConverter.DoubleToInt64Bits(v[i]);
                    uint lo = (uint)(val & 0xFFFFFFFF);
                    uint hi = (uint)((val >> 32) & 0xFFFFFFFF);

                    h ^= lo; h *= 1099511628211UL;
                    h ^= hi; h *= 1099511628211UL;
                }
            }
            return h;
        }
    }
}
