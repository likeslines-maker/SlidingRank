using System;
using System.Collections.Generic;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Random Hyperplane LSH (Signed Random Projections) для cosine/dot.
    /// Требует нормализованных векторов (желательно),тогда dot ~ cosine.
    /// </summary>
    public sealed class RandomHyperplaneLshIndex
    {
        private readonly EmbeddingMatrix _db;
        private readonly EmbeddingLshConfig _cfg;

        // planes:TotalBits * Dim
        private readonly float[] _planes;

        // band -> bucketKey -> list of ids
        private readonly Dictionary<ushort, List<int>>[] _buckets;

        public EmbeddingLshConfig Config => _cfg;

        public RandomHyperplaneLshIndex(in EmbeddingMatrix db, EmbeddingLshConfig cfg)
        {
            cfg.Validate();
            _db = db;
            _cfg = cfg;

            _planes = new float[_cfg.TotalBits * _db.Dim];
            FillGaussianPlanes(_planes, _cfg.Seed);

            _buckets = new Dictionary<ushort, List<int>>[_cfg.Bands];
            for (int b = 0; b < _cfg.Bands; b++)
                _buckets[b] = new Dictionary<ushort, List<int>>(capacity: 1 << 12);
        }

        /// <summary>Построить индекс по базе.</summary>
        public void Build()
        {
            for (int b = 0; b < _cfg.Bands; b++)
                _buckets[b].Clear();

            // для каждого вектора считаем ключи по бэндам
            for (int id = 0; id < _db.Count; id++)
            {
                var v = _db.Row(id);

                for (int band = 0; band < _cfg.Bands; band++)
                {
                    ushort key = ComputeBandKey(v, band);

                    if (!_buckets[band].TryGetValue(key, out var list))
                    {
                        list = new List<int>(8);
                        _buckets[band][key] = list;
                    }
                    list.Add(id);
                }
            }
        }

        /// <summary>
        /// Собирает кандидатов (union по бэндам) с дедупликацией через mark/epoch.
        /// Возвращает количество кандидатов.
        /// </summary>
        public int QueryCandidates(
        ReadOnlySpan<float> query,
        List<int> outCandidates,
        int[] mark,
        ref int epoch,
        int maxCandidates)
        {
            if (query.Length != _db.Dim) throw new ArgumentException("Query dim mismatch.");
            if (outCandidates == null) throw new ArgumentNullException(nameof(outCandidates));
            if (mark == null) throw new ArgumentNullException(nameof(mark));
            if (mark.Length < _db.Count) throw new ArgumentException("mark length must be >= db.Count");
            if (maxCandidates <= 0) maxCandidates = _cfg.MaxCandidates;

            outCandidates.Clear();

            epoch++;
            if (epoch == int.MaxValue)
            {
                Array.Clear(mark);
                epoch = 1;
            }

            for (int band = 0; band < _cfg.Bands; band++)
            {
                ushort key = ComputeBandKey(query, band);

                if (!_buckets[band].TryGetValue(key, out var list)) continue;

                for (int i = 0; i < list.Count; i++)
                {
                    int id = list[i];
                    if (mark[id] == epoch) continue;
                    mark[id] = epoch;
                    outCandidates.Add(id);

                    if (outCandidates.Count >= maxCandidates)
                        return outCandidates.Count;
                }
            }

            return outCandidates.Count;
        }

        private ushort ComputeBandKey(ReadOnlySpan<float> v, int band)
        {
            // BitsPerBand <= 16 => key fits ushort
            int dim = _db.Dim;
            int bitsPerBand = _cfg.BitsPerBand;

            int bitStart = band * bitsPerBand;
            int planesBase = bitStart * dim;

            ushort key = 0;

            for (int k = 0; k < bitsPerBand; k++)
            {
                // dot(v,plane_k) >= 0 -> bit 1
                float dot = 0;
                int planeOff = planesBase + k * dim;

                for (int j = 0; j < dim; j++)
                    dot += v[j] * _planes[planeOff + j];

                if (dot >= 0)
                    key |= (ushort)(1 << k);
            }

            return key;
        }

        private static void FillGaussianPlanes(float[] planes, int seed)
        {
            // Box–Muller
            var rng = new Random(seed);
            for (int i = 0; i < planes.Length; i += 2)
            {
                double u1 = 1.0 - rng.NextDouble();
                double u2 = 1.0 - rng.NextDouble();
                double r = Math.Sqrt(-2.0 * Math.Log(u1));
                double th = 2.0  *Math.PI* u2;

                float z0 = (float)(r * Math.Cos(th));
                float z1 = (float)(r * Math.Sin(th));

                planes[i] = z0;
                if (i + 1 < planes.Length) planes[i + 1] = z1;
            }
        }
    }
}
