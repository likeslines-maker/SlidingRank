using System;
using System.Threading.Tasks;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// No-alloc batch helpers that write results into caller-provided buffer.
    /// NOTE:still depends on allocations inside EmbeddingAnnSearch.NearestByDot (if any).
    /// </summary>
    public static class EmbeddingAnnSearchEx
    {
        /// <summary>
        /// Compatibility overload:accepts float[][] and can run parallel.
        /// Output is written into dst (no output allocation).
        /// </summary>
        public static void NearestByDotBatchNoAlloc(
        EmbeddingMatrix db,
        RandomHyperplaneLshIndex index,
        float[][] queriesNorm,
        Span<int> dst,
        bool parallel,
        int maxDegreeOfParallelism)
        {
            if (queriesNorm == null) throw new ArgumentNullException(nameof(queriesNorm));
            if (dst.Length < queriesNorm.Length) throw new ArgumentException("dst too small");

            if (!parallel || queriesNorm.Length == 0)
            {
                for (int i = 0; i < queriesNorm.Length; i++)
                    dst[i] = EmbeddingAnnSearch.NearestByDot(db, index, queriesNorm[i]);
                return;
            }

            var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism) };

            // Span<int> нельзя захватить в Parallel.For,поэтому пишем во временный массив и копируем.
            // (Если хотите полностью без аллокаций и с parallel — нужен другой контракт:dst как int[]).
            int[] tmp = new int[queriesNorm.Length];

            Parallel.For(0, queriesNorm.Length, po, i =>
            {
                tmp[i] = EmbeddingAnnSearch.NearestByDot(db, index, queriesNorm[i]);
            });

            tmp.AsSpan().CopyTo(dst);
        }

        /// <summary>
        /// New overload:accepts ReadOnlySpan&lt;float[]&gt; (no allocation for the query container).
        /// Single-thread,output into dst.
        /// </summary>
        public static void NearestByDotBatchNoAlloc(
        EmbeddingMatrix db,
        RandomHyperplaneLshIndex index,
        ReadOnlySpan<float[]> queriesNorm,
        Span<int> dst)
        {
            if (dst.Length < queriesNorm.Length) throw new ArgumentException("dst too small");

            for (int i = 0; i < queriesNorm.Length; i++)
                dst[i] = EmbeddingAnnSearch.NearestByDot(db, index, queriesNorm[i]);
        }
    }
}
