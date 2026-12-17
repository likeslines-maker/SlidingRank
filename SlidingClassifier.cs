using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;

namespace SlidingRank.ML
{
    public sealed class SlidingClassifier
    {
        private readonly ConcurrentDictionary<ulong, string> _classificationTable;

        private int _featureCount;
        private int _quantizationLevels;
        private double _quantizationStep;

        private bool _enableInterpolation;
        private bool _enableNearestNeighbor;
        private bool _enableIndexedNN;

        private readonly List<int[]> _entryFeatures = new();
        private readonly List<string> _entryLabels = new();

        private LshIndex? _lsh;
        private LshConfig _lshConfig;

        public SlidingClassifier(int featureCount, int quantizationLevels = 100)
        {
            _featureCount = featureCount;
            _quantizationLevels = quantizationLevels;
            _quantizationStep = 1.0 / quantizationLevels;
            _classificationTable = new ConcurrentDictionary<ulong, string>();
        }

        public void Train(
            IEnumerable<(double[] features, string label)> trainingData,
            bool enableInterpolation = false,
            bool enableNearestNeighbor = false,
            bool enableIndexedNN = false,
            LshConfig? lshConfig = null)
        {
            _enableInterpolation = enableInterpolation;
            _enableNearestNeighbor = enableNearestNeighbor;
            _enableIndexedNN = enableIndexedNN;
            _lshConfig = lshConfig ?? LshConfig.Default;

            var data = trainingData.ToList();

            _classificationTable.Clear();
            _entryFeatures.Clear();
            _entryLabels.Clear();

            for (int i = 0; i < data.Count; i++)
            {
                EnsureFeatureLength(data[i].features.Length);

                var q = new int[_featureCount];
                QuantizeToSpan(data[i].features, q);

                ulong key = CreateKey(q);
                _classificationTable[key] = data[i].label;

                _entryFeatures.Add(q);
                _entryLabels.Add(data[i].label);
            }

            if (_enableInterpolation)
                AddInterpolationEntries(data);

            if (_enableIndexedNN)
            {
                _lsh = new LshIndex(
                    _featureCount,
                    _lshConfig.Bands,
                    _lshConfig.DimsPerBand,
                    _lshConfig.Seed);

                _lsh.Build(_entryFeatures);
            }
        }

        public bool TryPredictFast(double[] features, out string label)
        {
            EnsureFeatureLength(features.Length);

            int[]? rented = null;
            Span<int> q = _featureCount <= 64
                ? stackalloc int[_featureCount]
                : (rented = ArrayPool<int>.Shared.Rent(_featureCount));

            QuantizeToSpan(features, q);
            ulong key = CreateKey(q);

            bool ok = _classificationTable.TryGetValue(key, out label);

            if (rented != null)
                ArrayPool<int>.Shared.Return(rented);

            return ok;
        }

        private void QuantizeToSpan(double[] features, Span<int> quantized)
        {
            for (int i = 0; i < _featureCount; i++)
            {
                double normalized = (features[i] + 1.0) * 0.5;
                int q = (int)Math.Round(normalized / _quantizationStep);
                quantized[i] = Math.Clamp(q, 0, _quantizationLevels - 1);
            }
        }

        private static ulong CreateKey(ReadOnlySpan<int> quantized)
        {
            ulong hash = 14695981039346656037UL;
            for (int i = 0; i < quantized.Length; i++)
            {
                hash ^= (ulong)quantized[i];
                hash *= 1099511628211UL;
            }
            return hash;
        }

        public void Load(string path)
        {
            using var r = new BinaryReader(File.OpenRead(path));

            _featureCount = r.ReadInt32();
            _quantizationLevels = r.ReadInt32();
            _quantizationStep = 1.0 / _quantizationLevels;

            int count = r.ReadInt32();

            _classificationTable.Clear();
            _entryFeatures.Clear();
            _entryLabels.Clear();

            _lsh = null;
            _enableIndexedNN = false;
            _enableNearestNeighbor = false;

            for (int i = 0; i < count; i++)
            {
                ulong key = r.ReadUInt64();
                string label = r.ReadString();
                _classificationTable[key] = label;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void EnsureFeatureLength(int length)
        {
            if (length != _featureCount)
                throw new ArgumentException(
                    $"Feature length mismatch. Expected {_featureCount}, got {length}");
        }

        private void AddInterpolationEntries(List<(double[] features, string label)> data)
        {
            int limit = Math.Min(1000, data.Count);

            for (int i = 0; i < limit; i++)
            {
                for (int j = i + 1; j < limit; j++)
                {
                    if (data[i].label != data[j].label)
                        continue;

                    var interpolated = Interpolate(data[i].features, data[j].features);
                    Span<int> q = stackalloc int[_featureCount];
                    QuantizeToSpan(interpolated, q);

                    ulong key = CreateKey(q);
                    _classificationTable.TryAdd(key, data[i].label);
                }
            }
        }

        private static double[] Interpolate(double[] a, double[] b)
        {
            var r = new double[a.Length];
            for (int i = 0; i < a.Length; i++)
                r[i] = (a[i] + b[i]) * 0.5;
            return r;
        }
    }

    

    public readonly struct LshConfig
    {
        public int Bands { get; }
        public int DimsPerBand { get; }
        public int MaxCandidates { get; }
        public int Seed { get; }

        public LshConfig(int bands, int dimsPerBand, int maxCandidates, int seed = 123)
        {
            Bands = bands;
            DimsPerBand = dimsPerBand;
            MaxCandidates = maxCandidates;
            Seed = seed;
        }

        public static LshConfig Default =>
            new LshConfig(bands: 6, dimsPerBand: 4, maxCandidates: 1000);
    }

    public sealed class LshIndex
    {
        private readonly int _bands;
        private readonly int[][] _bandDims;
        private readonly Dictionary<ulong, List<int>>[] _buckets;

        public LshIndex(int featureCount, int bands, int dimsPerBand, int seed = 123)
        {
            if (featureCount <= 0) throw new ArgumentOutOfRangeException(nameof(featureCount));
            if (bands <= 0) throw new ArgumentOutOfRangeException(nameof(bands));
            if (dimsPerBand <= 0) throw new ArgumentOutOfRangeException(nameof(dimsPerBand));

            _bands = bands;
            _bandDims = new int[bands][];
            _buckets = new Dictionary<ulong, List<int>>[bands];

            var rnd = new Random(seed);

            for (int b = 0; b < bands; b++)
            {
                _buckets[b] = new Dictionary<ulong, List<int>>();
                var dims = new HashSet<int>();

                while (dims.Count < dimsPerBand)
                    dims.Add(rnd.Next(featureCount));

                _bandDims[b] = new List<int>(dims).ToArray();
            }
        }

        public void Build(IReadOnlyList<int[]> features)
        {
            for (int id = 0; id < features.Count; id++)
            {
                var f = features[id];

                for (int b = 0; b < _bands; b++)
                {
                    ulong key = HashBand(f, _bandDims[b]);

                    if (!_buckets[b].TryGetValue(key, out var list))
                    {
                        list = new List<int>(8);
                        _buckets[b][key] = list;
                    }

                    list.Add(id);
                }
            }
        }

        /// <summary>
        /// Детерминированный Query:кандидаты сортируются по id
        /// </summary>
        public List<int> Query(ReadOnlySpan<int> query, int maxCandidates)
        {
            var seen = new HashSet<int>();
            var result = new List<int>(Math.Min(maxCandidates, 64));

            for (int b = 0; b < _bands; b++)
            {
                ulong key = HashBand(query, _bandDims[b]);

                if (_buckets[b].TryGetValue(key, out var list))
                {
                    for (int i = 0; i < list.Count; i++)
                    {
                        int id = list[i];

                        if (seen.Add(id))
                        {
                            result.Add(id);

                            if (result.Count >= maxCandidates)
                                goto SORT_AND_TRIM;
                        }
                    }
                }
            }

        SORT_AND_TRIM:
            result.Sort(); // детерминированный порядок

            if (result.Count > maxCandidates)
                result = result.GetRange(0, maxCandidates);

            return result;
        }

        private static ulong HashBand(ReadOnlySpan<int> f, int[] dims)
        {
            ulong hash = 14695981039346656037UL; // FNV offset basis

            for (int i = 0; i < dims.Length; i++)
            {
                hash ^= (ulong)f[dims[i]];
                hash *= 1099511628211UL; // FNV prime
            }

            return hash;
        }
    }

}
