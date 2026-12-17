using System;
using System.Buffers;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// ANN поиск:LSH candidates -> exact rerank.
    /// Версия без аллокаций на каждый запрос:
    /// - переиспользует QueryState (ThreadStatic) в single-query методах
    /// - не делает Array.Clear(mark) на каждый запрос (использует epoch)
    /// </summary>
    public static class EmbeddingAnnSearch
    {
        // ThreadStatic state for single-query calls (no allocations per call)
        [ThreadStatic]
        private static QueryState? _tsState;

        /// <summary>
        /// Nearest по dot (для нормализованных векторов == cosine).
        /// Без аллокаций на каждый вызов.
        /// </summary>
        public static int NearestByDot(
        in EmbeddingMatrix db,
        RandomHyperplaneLshIndex index,
        ReadOnlySpan<float> query,
        int maxCandidatesOverride = 0)
        {
            if (query.Length != db.Dim) throw new ArgumentException("Query dim mismatch.");

            int maxCand = maxCandidatesOverride > 0 ? maxCandidatesOverride : index.Config.MaxCandidates;

            var state = GetThreadState(db.Count, Math.Min(maxCand, 4096));
            return NearestByDotCore(db, index, query, maxCand, state);
        }

        /// <summary>
        /// Top-K по dot (для нормализованных == cosine). outIdx/outScore длиной >= k.
        /// Без аллокаций на каждый вызов.
        /// </summary>
        public static int TopKByDot(
        in EmbeddingMatrix db,
        RandomHyperplaneLshIndex index,
        ReadOnlySpan<float> query,
        int k,
        Span<int> outIdx,
        Span<float> outScore,
        int maxCandidatesOverride = 0)
        {
            if (k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
            if (outIdx.Length < k || outScore.Length < k) throw new ArgumentException("Output spans must have length >= k.");
            if (query.Length != db.Dim) throw new ArgumentException("Query dim mismatch.");

            int maxCand = maxCandidatesOverride > 0 ? maxCandidatesOverride : index.Config.MaxCandidates;

            var state = GetThreadState(db.Count, Math.Min(maxCand, 4096));
            return TopKByDotCore(db, index, query, k, outIdx, outScore, maxCand, state);
        }

        /// <summary>
        /// Batch nearest по dot. Возвращает новый массив (аллоцирует результат).
        /// Если нужно без аллокаций результата — используйте NearestByDotBatchInto.
        /// </summary>
        public static int[] NearestByDotBatch(
        in EmbeddingMatrix db,
        RandomHyperplaneLshIndex index,
        float[][] queries,
        bool parallel,
        int maxDegreeOfParallelism,
        int maxCandidatesOverride = 0)
        {
            if (queries == null) throw new ArgumentNullException(nameof(queries));

            int[] result = new int[queries.Length];
            NearestByDotBatchInto(db, index, queries, result, parallel, maxDegreeOfParallelism, maxCandidatesOverride);
            return result;
        }

        /// <summary>
        /// Batch nearest по dot в заранее выделенный output (без аллокаций результата).
        /// </summary>
        public static void NearestByDotBatchInto(
        in EmbeddingMatrix db,
        RandomHyperplaneLshIndex index,
        float[][] queries,
        int[] result,
        bool parallel,
        int maxDegreeOfParallelism,
        int maxCandidatesOverride = 0)
        {
            if (queries == null) throw new ArgumentNullException(nameof(queries));
            if (result == null) throw new ArgumentNullException(nameof(result));
            if (result.Length < queries.Length) throw new ArgumentException("result too small");

            var dbLocal = db; // avoid capturing in-param
            int maxCand = maxCandidatesOverride > 0 ? maxCandidatesOverride : index.Config.MaxCandidates;

            if (!parallel || queries.Length == 0)
            {
                using var state = new QueryState(dbLocal.Count, Math.Min(maxCand, 4096));
                for (int i = 0; i < queries.Length; i++)
                {
                    var q = queries[i];
                    result[i] = q == null ? -1 : NearestByDotCore(dbLocal, index, q, maxCand, state);
                }
                return;
            }

            var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism) };

            Parallel.For(0, queries.Length, po,
            () => new QueryState(dbLocal.Count, Math.Min(maxCand, 4096)),
            (i, _, state) =>
            {
                var q = queries[i];
                result[i] = q == null ? -1 : NearestByDotCore(dbLocal, index, q, maxCand, state);
                return state;
            },
            state => state.Dispose());
        }

        // ===========================
        // Core implementations (no alloc)
        // ===========================
        private static int NearestByDotCore(
        in EmbeddingMatrix db,
        RandomHyperplaneLshIndex index,
        ReadOnlySpan<float> query,
        int maxCand,
        QueryState state)
        {
            state.Candidates.Clear();

            int got = index.QueryCandidates(query, state.Candidates, state.Mark, ref state.Epoch, maxCand);

            if (got == 0)
            {
                got = Math.Min(maxCand, db.Count);
                state.Candidates.Clear();
                for (int i = 0; i < got; i++)
                    state.Candidates.Add(state.Rng.Next(db.Count));
            }

            int bestIdx = -1;
            float best = float.NegativeInfinity;

            for (int i = 0; i < state.Candidates.Count; i++)
            {
                int id = state.Candidates[i];
                float s = SimdFloatMath.Dot(db.Data, id * db.Dim, query, 0, db.Dim);
                if (s > best) { best = s; bestIdx = id; }
            }

            return bestIdx;
        }

        private static int TopKByDotCore(
        in EmbeddingMatrix db,
        RandomHyperplaneLshIndex index,
        ReadOnlySpan<float> query,
        int k,
        Span<int> outIdx,
        Span<float> outScore,
        int maxCand,
        QueryState state)
        {
            state.Candidates.Clear();

            int got = index.QueryCandidates(query, state.Candidates, state.Mark, ref state.Epoch, maxCand);

            if (got == 0)
            {
                got = Math.Min(maxCand, db.Count);
                state.Candidates.Clear();
                for (int i = 0; i < got; i++)
                    state.Candidates.Add(state.Rng.Next(db.Count));
            }

            var top = new TopKMinFloat(k); // stores minimal values; we use -score

            for (int i = 0; i < state.Candidates.Count; i++)
            {
                int id = state.Candidates[i];
                float s = SimdFloatMath.Dot(db.Data, id * db.Dim, query, 0, db.Dim);
                top.Add(id, -s);
            }

            int take = Math.Min(k, top.Count);
            Span<int> tmpIdx = stackalloc int[take];
            Span<float> tmpVal = stackalloc float[take];
            top.CopyTo(tmpIdx, tmpVal);

            for (int i = 0; i < take; i++)
            {
                outIdx[i] = tmpIdx[i];
                outScore[i] = -tmpVal[i];
            }

            return take;
        }

        // ===========================
        // Thread-static state
        // ===========================
        private static QueryState GetThreadState(int markSize, int candidateCapacity)
        {
            var s = _tsState;
            if (s == null || s.Mark.Length < markSize)
            {
                s?.Dispose();
                s = new QueryState(markSize, candidateCapacity);
                _tsState = s;
            }
            else
            {
                s.EnsureCandidateCapacity(candidateCapacity);
            }
            return s;
        }

        private sealed class QueryState : IDisposable
        {
            public int[] Mark { get; private set; }
            public int Epoch;
            public List<int> Candidates { get; }
            public Random Rng { get; }

            public QueryState(int markSize, int candidateCapacity)
            {
                Mark = ArrayPool<int>.Shared.Rent(markSize);
                Array.Clear(Mark); // clear ONCE per state allocation
                Epoch = 1;

                Candidates = new List<int>(Math.Max(8, candidateCapacity));
                Rng = new Random(1337);
            }

            public void EnsureCandidateCapacity(int capacity)
            {
                if (Candidates.Capacity < capacity)
                    Candidates.Capacity = capacity;
            }

            public void Dispose()
            {
                // no clearArray:true (это дорого); при следующей аренде мы всё равно Array.Clear на создание нового QueryState
                ArrayPool<int>.Shared.Return(Mark, clearArray: false);
                Mark = Array.Empty<int>();
            }
        }
    }
}
