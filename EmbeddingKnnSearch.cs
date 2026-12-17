using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// kNN поиск по массиву эмбеддингов (float[][]),без аллокаций на запрос.
    /// </summary>
    public static class EmbeddingKnnSearch
    {
        /// <summary>
        /// Возвращает индекс ближайшего соседа по L2^2.
        /// </summary>
        public static int NearestByL2Squared(float[][] vectors, ReadOnlySpan<float> query)
        {
            if (vectors == null) throw new ArgumentNullException(nameof(vectors));
            int bestIdx = -1;
            float best = float.PositiveInfinity;

            for (int i = 0; i < vectors.Length; i++)
            {
                var v = vectors[i];
                if (v == null) continue;
                if (v.Length != query.Length) throw new ArgumentException("Vector length mismatch.");

                float d2 = SimdFloatDistance.L2Squared(v, query);
                if (d2 < best) { best = d2; bestIdx = i; }
            }

            return bestIdx;
        }

        /// <summary>
        /// Top-K ближайших по L2^2. Записывает результаты в outIndices/outDistances (длина >= K).
        /// </summary>
        public static int TopKByL2Squared(
        float[][] vectors,
        ReadOnlySpan<float> query,
        int k,
        Span<int> outIndices,
        Span<float> outDistances)
        {
            if (vectors == null) throw new ArgumentNullException(nameof(vectors));
            if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
            if (outIndices.Length < k || outDistances.Length < k)
                throw new ArgumentException("Output spans must have length >= k.");

            var topk = new TopKMin(k);

            for (int i = 0; i < vectors.Length; i++)
            {
                var v = vectors[i];
                if (v == null) continue;
                if (v.Length != query.Length) throw new ArgumentException("Vector length mismatch.");

                float d2 = SimdFloatDistance.L2Squared(v, query);
                topk.Add(i, d2);
            }

            topk.CopyTo(outIndices, outDistances);
            return Math.Min(topk.Count, k);
        }
    }
}
