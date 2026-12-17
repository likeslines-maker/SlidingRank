using System;

namespace SlidingRank.FastOps
{
    public static class SimdVectorNormalize
    {
        /// <summary>Нормализация вектора по L2 (in-place). Возвращает norm до нормализации.</summary>
        public static float NormalizeL2InPlace(Span<float> v, float eps = 1e-12f)
        {
            float sum = 0;
            for (int i = 0; i < v.Length; i++) sum += v[i] * v[i];

            float norm = MathF.Sqrt(sum);
            if (norm <= eps) return norm;

            float inv = 1.0f / norm;
            for (int i = 0; i < v.Length; i++) v[i] *= inv;

            return norm;
        }
    }
}
