using System;
using System.Buffers;
using System.Threading.Tasks;

namespace SlidingRank.FastOps
{
    public enum EmbeddingMetric
    {
        L2Squared,
        Dot,// larger is better
        Cosine // larger is better (если не нормализовано — будет считать norm)
    }

    public static class EmbeddingSearch
    {
        /// <summary>
        /// Поиск ближайшего по метрике для одного query.
        /// Возвращает индекс (или -1).
        /// </summary>
        public static int Nearest(in EmbeddingMatrix db, ReadOnlySpan<float> query, EmbeddingMetric metric)
        {
            if (query.Length != db.Dim) throw new ArgumentException("Query dim mismatch.");
            if (db.Count == 0) return -1;

            int bestIdx = -1;

            if (metric == EmbeddingMetric.L2Squared)
            {
                float best = float.PositiveInfinity;
                for (int i = 0; i < db.Count; i++)
                {
                    float d2 = SimdFloatMath.L2Squared(db.Data, i * db.Dim, query, 0, db.Dim);
                    if (d2 < best) { best = d2; bestIdx = i; }
                }
                return bestIdx;
            }

            if (metric == EmbeddingMetric.Dot)
            {
                float best = float.NegativeInfinity;
                for (int i = 0; i < db.Count; i++)
                {
                    float s = SimdFloatMath.Dot(db.Data, i * db.Dim, query, 0, db.Dim);
                    if (s > best) { best = s; bestIdx = i; }
                }
                return bestIdx;
            }

            // Cosine
            {
                float best = float.NegativeInfinity;
                float nq = SimdFloatMath.NormL2(query);
                float invNq = nq > 0 ? 1.0f / nq : 0;

                for (int i = 0; i < db.Count; i++)
                {
                    var row = db.Data.AsSpan(i * db.Dim, db.Dim);
                    float dot = SimdFloatMath.Dot(row, query);
                    float nr = SimdFloatMath.NormL2(row);
                    float denom = nr > 0 ? (nr * (1.0f / invNq)) : 0; // avoid extra mult? keep simple
                    float cos = (nr > 0 && nq > 0) ? (dot / (nr * nq)) : 0;

                    if (cos > best) { best = cos; bestIdx = i; }
                }
                return bestIdx;
            }
        }

        /// <summary>
        /// Top-K для одного query. Для L2Squared возвращает K минимальных dist^2.
        /// Для Dot/Cosine возвращает K максимальных score (в values лежит score).
        /// </summary>
        public static void TopK(
        in EmbeddingMatrix db,
        ReadOnlySpan<float> query,
        EmbeddingMetric metric,
        int k,
        Span<int> outIdx,
        Span<float> outVal)
        {
            if (query.Length != db.Dim) throw new ArgumentException("Query dim mismatch.");
            if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
            if (outIdx.Length < k || outVal.Length < k) throw new ArgumentException("Output spans must have length >= k.");

            if (db.Count == 0)
            {
                outIdx.Slice(0, k).Fill(-1);
                outVal.Slice(0, k).Fill(float.NaN);
                return;
            }

            // For "max" metrics,store negative score to reuse TopKMin
            bool isMin = metric == EmbeddingMetric.L2Squared;
            var top = new TopKMinFloat(k);

            if (metric == EmbeddingMetric.L2Squared)
            {
                for (int i = 0; i < db.Count; i++)
                {
                    float d2 = SimdFloatMath.L2Squared(db.Data, i * db.Dim, query, 0, db.Dim);
                    top.Add(i, d2);
                }
                top.CopyTo(outIdx, outVal);
                return;
            }

            if (metric == EmbeddingMetric.Dot)
            {
                for (int i = 0; i < db.Count; i++)
                {
                    float s = SimdFloatMath.Dot(db.Data, i * db.Dim, query, 0, db.Dim);
                    top.Add(i, -s);
                }
                // convert back
                Span<int> idxTmp = stackalloc int[k];
                Span<float> vTmp = stackalloc float[k];
                top.CopyTo(idxTmp, vTmp);
                for (int i = 0; i < k; i++)
                {
                    outIdx[i] = idxTmp[i];
                    outVal[i] = -vTmp[i];
                }
                return;
            }

            // Cosine
            {
                float nq = SimdFloatMath.NormL2(query);

                for (int i = 0; i < db.Count; i++)
                {
                    var row = db.Data.AsSpan(i * db.Dim, db.Dim);
                    float dot = SimdFloatMath.Dot(row, query);
                    float nr = SimdFloatMath.NormL2(row);
                    float cos = (nr > 0 && nq > 0) ? (dot / (nr * nq)) : 0;
                    top.Add(i, -cos);
                }

                Span<int> idxTmp = stackalloc int[k];
                Span<float> vTmp = stackalloc float[k];
                top.CopyTo(idxTmp, vTmp);
                for (int i = 0; i < k; i++)
                {
                    outIdx[i] = idxTmp[i];
                    outVal[i] = -vTmp[i];
                }
            }
        }

        /// <summary>
        /// Batch Nearest для множества запросов. Возвращает индексы.
        /// Для высокой производительности используйте плотные query-массивы (Nq*Dim),
        /// но для универсальности принимаем float[][].
        /// </summary>
        public static int[] NearestBatch(
 in EmbeddingMatrix db,
 float[][] queries,
 EmbeddingMetric metric,
 bool parallel,
 int maxDegreeOfParallelism)
        {
            if (queries == null) throw new ArgumentNullException(nameof(queries));

            var dbLocal = db; // <-- ключевой фикс

            int[] result = new int[queries.Length];

            if (!parallel || queries.Length == 0)
            {
                for (int i = 0; i < queries.Length; i++)
                    result[i] = queries[i] == null ? -1 : Nearest(dbLocal, queries[i], metric);

                return result;
            }

            var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism) };

            Parallel.For(0, queries.Length, po, i =>
            {
                var q = queries[i];
                result[i] = q == null ? -1 : Nearest(dbLocal, q, metric);
            });

            return result;
        }


        /// <summary>
        /// Batch TopK:для каждого query возвращает K индексов (2D массив).
        /// Избегает аллокаций внутри цикла (использует ArrayPool для буферов).
        /// </summary>
        public static int[][] TopKBatch(
 in EmbeddingMatrix db,
 float[][] queries,
 EmbeddingMetric metric,
 int k,
 bool parallel,
 int maxDegreeOfParallelism)
        {
            if (queries == null) throw new ArgumentNullException(nameof(queries));
            if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));

            var dbLocal = db; // <-- ключевой фикс

            int[][] outIdx = new int[queries.Length][];

            if (!parallel || queries.Length == 0)
            {
                float[] vals = new float[k]; // одна аллокация на весь single-thread проход
                for (int i = 0; i < queries.Length; i++)
                {
                    outIdx[i] = new int[k];
                    var q = queries[i];
                    if (q == null) { Array.Fill(outIdx[i], -1); continue; }

                    TopK(dbLocal, q, metric, k, outIdx[i], vals);
                }
                return outIdx;
            }

            var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism) };

            Parallel.For(0, queries.Length, po,
            () => ArrayPool<float>.Shared.Rent(k),
            (i, _, valsRented) =>
            {
                outIdx[i] = new int[k];
                var q = queries[i];
                if (q == null) { Array.Fill(outIdx[i], -1); return valsRented; }

                var vals = valsRented.AsSpan(0, k);
                Span<int> idxSpan = outIdx[i];
                TopK(dbLocal, q, metric, k, idxSpan, vals);

                return valsRented;
            },
            valsRented => ArrayPool<float>.Shared.Return(valsRented));

            return outIdx;
        }

    }
}
