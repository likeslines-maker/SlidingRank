using System;
using System.Numerics;

namespace SlidingRank.FastOps
{
    public static class SimdFloatMath
    {
        public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            if (a.Length != b.Length) throw new ArgumentException("Length mismatch.");
            return Dot(a, 0, b, 0, a.Length);
        }

        public static float L2Squared(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            if (a.Length != b.Length) throw new ArgumentException("Length mismatch.");
            return L2Squared(a, 0, b, 0, a.Length);
        }

        public static float Dot(ReadOnlySpan<float> a, int offA, ReadOnlySpan<float> b, int offB, int dim)
        {
            int i = 0;
            float sum = 0;

            if (Vector.IsHardwareAccelerated)
            {
                int w = Vector<float>.Count;
                Vector<float> acc = Vector<float>.Zero;

                for (; i + w <= dim; i += w)
                {
                    var va = new Vector<float>(a.Slice(offA + i, w));
                    var vb = new Vector<float>(b.Slice(offB + i, w));
                    acc += va * vb;
                }

                for (int k = 0; k < w; k++) sum += acc[k];
            }

            for (; i < dim; i++)
                sum += a[offA + i] * b[offB + i];

            return sum;
        }

        public static float L2Squared(ReadOnlySpan<float> a, int offA, ReadOnlySpan<float> b, int offB, int dim)
        {
            int i = 0;
            float sum = 0;

            if (Vector.IsHardwareAccelerated)
            {
                int w = Vector<float>.Count;
                Vector<float> acc = Vector<float>.Zero;

                for (; i + w <= dim; i += w)
                {
                    var va = new Vector<float>(a.Slice(offA + i, w));
                    var vb = new Vector<float>(b.Slice(offB + i, w));
                    var d = va - vb;
                    acc += d * d;
                }

                for (int k = 0; k < w; k++) sum += acc[k];
            }

            for (; i < dim; i++)
            {
                float d = a[offA + i] - b[offB + i];
                sum += d * d;
            }

            return sum;
        }

        public static float NormL2(ReadOnlySpan<float> v)
        {
            float s = 0;
            for (int i = 0; i < v.Length; i++) s += v[i] * v[i];
            return MathF.Sqrt(s);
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
