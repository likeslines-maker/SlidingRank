using System;
using System.Numerics;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// SIMD-операции для эмбеддингов float:dot,L2^2,cosine.
    /// Основа для kNN/LSH/ранжирования.
    /// </summary>
    public static class SimdFloatDistance
    {
        public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            if (a.Length != b.Length) throw new ArgumentException("Vector length mismatch.");

            int n = a.Length;
            int i = 0;
            float sum = 0;

            if (Vector.IsHardwareAccelerated)
            {
                int w = Vector<float>.Count;
                Vector<float> acc = Vector<float>.Zero;

                for (; i + w <= n; i += w)
                {
                    var va = new Vector<float>(a.Slice(i, w));
                    var vb = new Vector<float>(b.Slice(i, w));
                    acc += va * vb;
                }

                for (int k = 0; k < w; k++) sum += acc[k];
            }

            for (; i < n; i++) sum += a[i] * b[i];
            return sum;
        }

        public static float L2Squared(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            if (a.Length != b.Length) throw new ArgumentException("Vector length mismatch.");

            int n = a.Length;
            int i = 0;
            float sum = 0;

            if (Vector.IsHardwareAccelerated)
            {
                int w = Vector<float>.Count;
                Vector<float> acc = Vector<float>.Zero;

                for (; i + w <= n; i += w)
                {
                    var va = new Vector<float>(a.Slice(i, w));
                    var vb = new Vector<float>(b.Slice(i, w));
                    var d = va - vb;
                    acc += d * d;
                }

                for (int k = 0; k < w; k++) sum += acc[k];
            }

            for (; i < n; i++)
            {
                float d = a[i] - b[i];
                sum += d * d;
            }

            return sum;
        }

        public static float NormL2(ReadOnlySpan<float> a)
        {
            float sum = 0;
            for (int i = 0; i < a.Length; i++) sum += a[i] * a[i];
            return MathF.Sqrt(sum);
        }

        public static float CosineSimilarity(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            float dot = Dot(a, b);
            float na = NormL2(a);
            float nb = NormL2(b);
            float denom = na * nb;
            return denom > 0 ? (dot / denom) : 0;
        }
    }
}
