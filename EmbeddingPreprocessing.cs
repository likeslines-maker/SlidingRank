using System;

namespace SlidingRank.FastOps
{
    public static class EmbeddingPreprocessing
    {
        /// <summary>
        /// Нормализует все вектора в базе по L2 (in-place).
        /// После этого cosine similarity == dot product.
        /// </summary>
        public static void NormalizeRowsL2InPlace(in EmbeddingMatrix db, float eps = 1e-12f)
        {
            for (int i = 0; i < db.Count; i++)
            {
                var row = db.RowMutable(i);
                SimdVectorNormalize.NormalizeL2InPlace(row, eps);
            }
        }

        /// <summary>Нормализует query в отдельный буфер (чтобы не портить исходный).</summary>
        public static void NormalizeQueryL2(ReadOnlySpan<float> query, Span<float> dst, float eps = 1e-12f)
        {
            if (dst.Length < query.Length) throw new ArgumentException("dst too small");
            query.CopyTo(dst);
            SimdVectorNormalize.NormalizeL2InPlace(dst, eps);
        }
    }
}
