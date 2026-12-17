using System;
using System.Collections.Generic;

namespace SlidingRank.ML.Advanced
{
    internal sealed class SimpleBandLshIndex
    {
        private readonly int _dim;
        private readonly int _bands;
        private readonly int _dimsPerBand;
        private readonly int[][] _bandDims; // [band][dimsPerBand]
        private readonly Dictionary<ulong, List<int>>[] _maps;

        public int Dim => _dim;
        public int Bands => _bands;
        public int DimsPerBand => _dimsPerBand;

        public SimpleBandLshIndex(int dim, int bands, int dimsPerBand, int seed)
        {
            if (dim <= 0) throw new ArgumentOutOfRangeException(nameof(dim));
            if (bands <= 0) throw new ArgumentOutOfRangeException(nameof(bands));
            if (dimsPerBand <= 0) throw new ArgumentOutOfRangeException(nameof(dimsPerBand));

            _dim = dim;
            _bands = bands;
            _dimsPerBand = dimsPerBand;

            _bandDims = new int[_bands][];
            _maps = new Dictionary<ulong, List<int>>[_bands];

            var rng = new Random(seed);

            for (int b = 0; b < _bands; b++)
            {
                var dims = new int[_dimsPerBand];
                for (int k = 0; k < _dimsPerBand; k++)
                    dims[k] = rng.Next(_dim);

                _bandDims[b] = dims;
                _maps[b] = new Dictionary<ulong, List<int>>(capacity: 1 << 12);
            }
        }

        public void Build(IReadOnlyList<byte[]> vectors)
        {
            for (int b = 0; b < _bands; b++)
                _maps[b].Clear();

            for (int i = 0; i < vectors.Count; i++)
            {
                var v = vectors[i];
                for (int b = 0; b < _bands; b++)
                {
                    ulong h = HashBand(v, _bandDims[b]);
                    if (!_maps[b].TryGetValue(h, out var list))
                    {
                        list = new List<int>(8);
                        _maps[b][h] = list;
                    }
                    list.Add(i);
                }
            }
        }

        public void CollectCandidates(
        ReadOnlySpan<byte> q,
        int maxCandidates,
        int[] mark,
        ref int epoch,
        List<int> outCandidates)
        {
            outCandidates.Clear();

            epoch++;
            if (epoch == int.MaxValue)
            {
                Array.Clear(mark);
                epoch = 1;
            }

            for (int b = 0; b < _bands; b++)
            {
                ulong h = HashBand(q, _bandDims[b]);
                if (!_maps[b].TryGetValue(h, out var list)) continue;

                for (int t = 0; t < list.Count; t++)
                {
                    int id = list[t];
                    if (mark[id] == epoch) continue;
                    mark[id] = epoch;
                    outCandidates.Add(id);

                    if (outCandidates.Count >= maxCandidates)
                        return;
                }
            }
        }

        private static ulong HashBand(ReadOnlySpan<byte> v, int[] dims)
        {
            // FNV-1a-ish
            ulong hash = 14695981039346656037UL;
            for (int i = 0; i < dims.Length; i++)
            {
                hash ^= v[dims[i]];
                hash *= 1099511628211UL;
            }
            return hash;
        }

        private static ulong HashBand(byte[] v, int[] dims) => HashBand(v.AsSpan(), dims);
    }
}
