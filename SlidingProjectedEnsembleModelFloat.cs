using SlidingRank.ML;
using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

namespace SlidingRank.ML.Advanced
{
    public sealed class SlidingProjectedEnsembleModelFloat : ISlidingClassifierModel<float>
    {
        public SlidingInputType InputType => SlidingInputType.Float;

        // Для совместимости метаданных:
        public int QuantizationLevels => _opt.Members[0].QuantizationLevels;
        public bool EnableInterpolation => false;
        public bool EnableNearestNeighbor => true;
        public bool EnableIndexedNN => true;
        public LshConfig LshConfig => new LshConfig(_opt.Members[0].Bands, _opt.Members[0].DimsPerBand, _opt.Members[0].MaxCandidates, seed: 0);

        public int FallbackLabel { get; }
        public int? ExpectedFeatureCount => _opt.ExpectedFeatureCount;
        public bool AllowUnseenFeatureCount => _opt.AllowUnseenFeatureCount;

        public SlidingClassWeightingMode ClassWeightingMode => SlidingClassWeightingMode.None;
        public SlidingPredictionMode PredictionMode => SlidingPredictionMode.Standard;

        private readonly SlidingEnsembleOptions _opt;

        // training artifacts
        private int[] _labelSet = Array.Empty<int>(); // sorted unique labels
        private Dictionary<int, int> _labelToIndex = new();

        private Member[] _members = Array.Empty<Member>();

        public SlidingProjectedEnsembleModelFloat(SlidingEnsembleOptions options, int fallbackLabel = 0)
        {
            _opt = options ?? throw new ArgumentNullException(nameof(options));
            _opt.Validate();
            FallbackLabel = fallbackLabel;
        }

        // ------------------- Train -------------------
        public void Train(IEnumerable<(float[] Features, int Label)> data) =>
        TrainParallel(data, Environment.ProcessorCount);

        public void TrainParallel(IEnumerable<(float[] Features, int Label)> data) =>
        TrainParallel(data, Environment.ProcessorCount);

        public void TrainParallel(IEnumerable<(float[] Features, int Label)> data, int maxDegreeOfParallelism)
        {
            if (data == null) throw new ArgumentNullException(nameof(data));

            var samples = data.ToArray();
            if (samples.Length == 0) return;

            int inputDim = samples[0].Features?.Length ?? 0;
            if (inputDim <= 0) throw new ArgumentException("Empty feature vectors.");

            if (_opt.ExpectedFeatureCount.HasValue && _opt.ExpectedFeatureCount.Value != inputDim)
                throw new ArgumentException($"ExpectedFeatureCount={_opt.ExpectedFeatureCount.Value},got {inputDim}");

            if (!_opt.AllowUnseenFeatureCount)
            {
                for (int i = 0; i < samples.Length; i++)
                    if (samples[i].Features == null || samples[i].Features.Length != inputDim)
                        throw new ArgumentException("Variable feature length is not allowed for this model.");
            }

            // label set
            _labelSet = samples.Select(s => s.Label).Distinct().OrderBy(x => x).ToArray();
            _labelToIndex = new Dictionary<int, int>(_labelSet.Length);
            for (int i = 0; i < _labelSet.Length; i++) _labelToIndex[_labelSet[i]] = i;

            // build members
            _members = new Member[_opt.Members.Length];
            for (int m = 0; m < _members.Length; m++)
                _members[m] = new Member(_opt.Members[m], inputDim, _labelSet, _labelToIndex);

            var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism) };

            Parallel.For(0, _members.Length, po, m =>
            {
                _members[m].Train(samples);
            });
        }

        // ------------------- Predict -------------------
        public bool TryPredictFast(float[] features, out int label)
        {
            // В этой модели fast-path не гарантируем (можно добавить lookup по полному хэшу).
            label = FallbackLabel;
            return false;
        }

        public int Predict(float[] features)
        {
            if (features == null) return FallbackLabel;
            if (_opt.ExpectedFeatureCount.HasValue && features.Length != _opt.ExpectedFeatureCount.Value) return FallbackLabel;
            if (_members.Length == 0) return FallbackLabel;

            var local = new LocalState(_labelSet.Length, _opt.K, _members.Max(x => x.ProjDim), maxCand: _members.Max(x => x.MaxCandidates));
            try
            {
                return PredictOne(features, local);
            }
            finally
            {
                local.Dispose();
            }
        }

        public int[] PredictBatch(float[][] features) =>
        PredictBatch(features, useFastFirst: false, parallel: false, maxDegreeOfParallelism: 1);

        public int[] PredictBatch(float[][] features, bool useFastFirst) =>
        PredictBatch(features, useFastFirst, parallel: false, maxDegreeOfParallelism: 1);

        public int[] PredictBatch(float[][] features, bool useFastFirst, bool parallel, int maxDegreeOfParallelism)
        {
            if (features == null) throw new ArgumentNullException(nameof(features));
            if (_members.Length == 0) return new int[features.Length];

            int[] pred = new int[features.Length];

            int labelCount = _labelSet.Length;
            int k = _opt.K;
            int maxProj = _members.Max(x => x.ProjDim);
            int maxCand = _members.Max(x => x.MaxCandidates);

            if (!parallel || features.Length == 0)
            {
                using var local = new LocalState(labelCount, k, maxProj, maxCand);
                for (int i = 0; i < features.Length; i++)
                    pred[i] = PredictOne(features[i], local);
                return pred;
            }

            var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism) };

            Parallel.For(0, features.Length, po,
            () => new LocalState(labelCount, k, maxProj, maxCand),
            (i, _, local) =>
            {
                pred[i] = PredictOne(features[i], local);
                return local;
            },
            local => local.Dispose());

            return pred;
        }

        private int PredictOne(float[] features, LocalState local)
        {
            if (features == null) return FallbackLabel;

            if (_opt.ExpectedFeatureCount.HasValue && features.Length != _opt.ExpectedFeatureCount.Value)
                return FallbackLabel;

            int L = _labelSet.Length;
            Span<double> ensembleScores = local.EnsembleScores.AsSpan(0, L);
            ensembleScores.Clear();

            for (int mi = 0; mi < _members.Length; mi++)
            {
                _members[mi].ScoreKnnMulticlass(
                features,
                _opt.K,
                _opt.Sigma,
                _opt.PriorStrength,
                local,
                out Span<double> memberScores);

                // accumulate
                for (int c = 0; c < L; c++)
                    ensembleScores[c] += memberScores[c];
            }

            // average
            double inv = 1.0 / _members.Length;
            int bestIdx = 0;
            double best = ensembleScores[0] * inv;

            for (int c = 1; c < L; c++)
            {
                double v = ensembleScores[c] * inv;
                if (v > best) { best = v; bestIdx = c; }
            }

            return _labelSet[bestIdx];
        }

        // ------------------- Evaluate helper (optional) -------------------
        public SlidingBatchMetrics EvaluateBatch(float[][] features, int[] trueLabels, bool useFastFirst = false, bool parallel = false, int maxDegreeOfParallelism = 1)
        {
            int[] predicted = PredictBatch(features, useFastFirst, parallel, maxDegreeOfParallelism);
            return SlidingBatchEvaluator.EvaluatePredictions(predicted, trueLabels);
        }

        // ------------------- Save/Load (binary) -------------------
        public void Save(string path)
        {
            if (path == null) throw new ArgumentNullException(nameof(path));
            using var fs = File.Create(path);
            using var bw = new BinaryWriter(fs);

            bw.Write(0x5352454E); // 'SREN'
            bw.Write(1); // version

            bw.Write(FallbackLabel);
            bw.Write(_opt.ExpectedFeatureCount ?? -1);
            bw.Write(_opt.AllowUnseenFeatureCount);

            bw.Write(_opt.K);
            bw.Write(_opt.Sigma);
            bw.Write(_opt.PriorStrength);

            // label set
            bw.Write(_labelSet.Length);
            for (int i = 0; i < _labelSet.Length; i++) bw.Write(_labelSet[i]);

            // members
            bw.Write(_members.Length);
            for (int m = 0; m < _members.Length; m++)
                _members[m].Save(bw);
        }

        public static SlidingProjectedEnsembleModelFloat Load(string path)
        {
            using var fs = File.OpenRead(path);
            using var br = new BinaryReader(fs);

            int magic = br.ReadInt32();
            if (magic != 0x5352454E) throw new InvalidDataException("Bad magic.");

            int ver = br.ReadInt32();
            if (ver != 1) throw new InvalidDataException("Unsupported version.");

            int fallback = br.ReadInt32();
            int exp = br.ReadInt32();
            bool allowUnseen = br.ReadBoolean();

            int k = br.ReadInt32();
            double sigma = br.ReadDouble();
            double priorStrength = br.ReadDouble();

            int labelCount = br.ReadInt32();
            int[] labels = new int[labelCount];
            for (int i = 0; i < labelCount; i++) labels[i] = br.ReadInt32();

            int memberCount = br.ReadInt32();
            var memberOpts = new EnsembleMemberOptions[memberCount];

            // We will load full members with their trained state; options here are placeholders.
            for (int i = 0; i < memberCount; i++)
                memberOpts[i] = new EnsembleMemberOptions();

            var opt = new SlidingEnsembleOptions
            {
                ExpectedFeatureCount = exp < 0 ? null : exp,
                AllowUnseenFeatureCount = allowUnseen,
                K = k,
                Sigma = sigma,
                PriorStrength = priorStrength,
                Members = memberOpts
            };

            var model = new SlidingProjectedEnsembleModelFloat(opt, fallback);
            model._labelSet = labels;
            model._labelToIndex = labels.Select((lab, idx) => (lab, idx)).ToDictionary(x => x.lab, x => x.idx);

            model._members = new Member[memberCount];
            for (int m = 0; m < memberCount; m++)
                model._members[m] = Member.Load(br, labels, model._labelToIndex);

            return model;
        }

        // ------------------- internal types -------------------
        private sealed class Member
        {
            private readonly EnsembleMemberOptions _mopt;
            private readonly int _inputDim;

            private readonly SparseRandomProjector _proj;

            // quant params
            private readonly int _levels;
            private float[] _min;
            private float[] _max;
            private float[] _scale;
            private float[] _bias;

            // train storage (compressed)
            private readonly List<byte[]> _qVectors = new();
            private int[] _labelsByIndex = Array.Empty<int>();

            // priors
            private readonly int[] _labelSet;
            private readonly Dictionary<int, int> _labelToIndex;
            private double[] _priors; // per label index

            // LSH
            private readonly SimpleBandLshIndex _lsh;
            private readonly int _maxCandidates;

            public int ProjDim => _proj.ProjDim;
            public int MaxCandidates => _maxCandidates;

            public Member(
            EnsembleMemberOptions mopt,
            int inputDim,
            int[] labelSet,
            Dictionary<int, int> labelToIndex)
            {
                _mopt = mopt;
                _inputDim = inputDim;

                _levels = mopt.QuantizationLevels;

                _proj = new SparseRandomProjector(inputDim, mopt.ProjectionDim, mopt.HashesPerFeature, mopt.ProjectionSeed);

                _min = new float[_proj.ProjDim];
                _max = new float[_proj.ProjDim];
                _scale = new float[_proj.ProjDim];
                _bias = new float[_proj.ProjDim];

                _labelSet = labelSet;
                _labelToIndex = labelToIndex;

                _priors = new double[labelSet.Length];

                _lsh = new SimpleBandLshIndex(_proj.ProjDim, mopt.Bands, mopt.DimsPerBand, seed: mopt.ProjectionSeed * 997 + 17);
                _maxCandidates = mopt.MaxCandidates;
            }

            public void Train((float[] Features, int Label)[] samples)
            {
                int n = samples.Length;
                _qVectors.Clear();
                _qVectors.Capacity = n;
                _labelsByIndex = new int[n];

                // init min/max
                for (int j = 0; j < _proj.ProjDim; j++)
                {
                    _min[j] = float.PositiveInfinity;
                    _max[j] = float.NegativeInfinity;
                }

                float[] projBuf = ArrayPool<float>.Shared.Rent(_proj.ProjDim);
                try
                {
                    // pass1:compute min/max in projected space
                    for (int i = 0; i < n; i++)
                    {
                        var x = samples[i].Features;
                        if (x == null || x.Length != _inputDim)
                            throw new ArgumentException("Feature length mismatch in training data.");

                        _proj.Project(x, projBuf.AsSpan(0, _proj.ProjDim));

                        for (int j = 0; j < _proj.ProjDim; j++)
                        {
                            float v = projBuf[j];
                            if (v < _min[j]) _min[j] = v;
                            if (v > _max[j]) _max[j] = v;
                        }
                    }

                    // build quant params
                    for (int j = 0; j < _proj.ProjDim; j++)
                    {
                        float range = _max[j] - _min[j];
                        if (range > 0)
                        {
                            _scale[j] = (_levels - 1) / range;
                            _bias[j] = -_min[j] * _scale[j];
                        }
                        else
                        {
                            _scale[j] = 0;
                            _bias[j] = (_levels - 1) * 0.5f;
                        }
                    }

                    // priors
                    var counts = new int[_labelSet.Length];
                    for (int i = 0; i < n; i++)
                    {
                        if (_labelToIndex.TryGetValue(samples[i].Label, out int li))
                            counts[li]++;
                    }

                    for (int c = 0; c < counts.Length; c++)
                        _priors[c] = n > 0 ? (double)counts[c] / n : 0;

                    // pass2:store quantized vectors
                    for (int i = 0; i < n; i++)
                    {
                        _labelsByIndex[i] = samples[i].Label;

                        _proj.Project(samples[i].Features, projBuf.AsSpan(0, _proj.ProjDim));

                        byte[] q = new byte[_proj.ProjDim];
                        QuantizeToBytes(projBuf.AsSpan(0, _proj.ProjDim), q);
                        _qVectors.Add(q);
                    }

                    // LSH build
                    _lsh.Build(_qVectors);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(projBuf);
                }
            }

            public void ScoreKnnMulticlass(
            float[] x,
            int K,
            double sigma,
            double priorStrength,
            LocalState local,
            out Span<double> scores)
            {
                int L = _labelSet.Length;
                scores = local.MemberScores.AsSpan(0, L);
                scores.Clear();

                // project + quantize query
                Span<float> proj = local.ProjBuf.AsSpan(0, _proj.ProjDim);
                _proj.Project(x, proj);

                Span<byte> q = local.QueryQ.AsSpan(0, _proj.ProjDim);
                QuantizeToBytes(proj, q);

                local.EnsureMarkSize(_qVectors.Count);
                // collect candidates
                _lsh.CollectCandidates(q, maxCandidates: _maxCandidates, mark: local.Mark, ref local.Epoch, local.Candidates);

                // if LSH returns nothing — fallback to small random set to avoid empty
                if (local.Candidates.Count == 0)
                {
                    int n = _qVectors.Count;
                    int take = Math.Min(_maxCandidates, n);
                    var rng = local.Rng;
                    for (int t = 0; t < take; t++)
                        local.Candidates.Add(rng.Next(n));
                }

                // top-K (distance)
                int takeK = Math.Min(K, local.Candidates.Count);
                if (takeK <= 0) return;

                // init top buffers
                for (int i = 0; i < takeK; i++)
                {
                    local.TopD2[i] = int.MaxValue;
                    local.TopLabelIndex[i] = -1;
                }

                int filled = 0;

                for (int ci = 0; ci < local.Candidates.Count; ci++)
                {
                    int id = local.Candidates[ci];
                    var vec = _qVectors[id];

                    int d2 = SumSqByte(vec, q);

                    int lab = _labelsByIndex[id];
                    if (!_labelToIndex.TryGetValue(lab, out int li))
                        continue;

                    if (filled < takeK)
                    {
                        local.TopD2[filled] = d2;
                        local.TopLabelIndex[filled] = li;
                        filled++;
                        continue;
                    }

                    int worst = 0;
                    int worstD = local.TopD2[0];
                    for (int i = 1; i < takeK; i++)
                    {
                        int dd = local.TopD2[i];
                        if (dd > worstD) { worstD = dd; worst = i; }
                    }
                    if (d2 < worstD)
                    {
                        local.TopD2[worst] = d2;
                        local.TopLabelIndex[worst] = li;
                    }
                }

                if (filled == 0) return;

                // stable weights
                int minD2 = local.TopD2[0];
                for (int i = 1; i < filled; i++)
                    if (local.TopD2[i] < minD2) minD2 = local.TopD2[i];

                double denom = 2.0 * sigma * sigma;

                double wSum = 0;
                for (int i = 0; i < filled; i++)
                {
                    int li = local.TopLabelIndex[i];
                    if (li < 0) continue;
                    double w = Math.Exp(-(local.TopD2[i] - minD2) / denom);
                    scores[li] += w;
                    wSum += w;
                }

                if (wSum <= 0) return;

                // Dirichlet smoothing with priors:(w + alpha*prior)/(wSum+alpha)
                double alpha = priorStrength;

                for (int c = 0; c < L; c++)
                    scores[c] = (scores[c] + alpha * _priors[c]) / (wSum + alpha);
            }

            private void QuantizeToBytes(ReadOnlySpan<float> v, Span<byte> q)
            {
                for (int i = 0; i < q.Length; i++)
                {
                    float s = _scale[i];
                    float b = _bias[i];

                    int qi;
                    if (s == 0)
                        qi = (_levels - 1) / 2;
                    else
                        qi = (int)MathF.Round(v[i] * s + b);

                    if (qi < 0) qi = 0;
                    if (qi > _levels - 1) qi = _levels - 1;

                    q[i] = (byte)qi;
                }
            }

            private static int SumSqByte(byte[] a, ReadOnlySpan<byte> b)
            {
                int sum = 0;
                for (int i = 0; i < a.Length; i++)
                {
                    int d = a[i] - b[i];
                    sum += d * d;
                }
                return sum;
            }

            public void Save(BinaryWriter bw)
            {
                // member options needed to re-create structure
                bw.Write(_inputDim);
                bw.Write(_mopt.ProjectionDim);
                bw.Write(_mopt.HashesPerFeature);
                bw.Write(_mopt.ProjectionSeed);
                bw.Write(_mopt.QuantizationLevels);
                bw.Write(_mopt.Bands);
                bw.Write(_mopt.DimsPerBand);
                bw.Write(_mopt.MaxCandidates);

                // quant params
                bw.Write(_min.Length);
                for (int i = 0; i < _min.Length; i++) bw.Write(_min[i]);
                for (int i = 0; i < _max.Length; i++) bw.Write(_max[i]);
                for (int i = 0; i < _scale.Length; i++) bw.Write(_scale[i]);
                for (int i = 0; i < _bias.Length; i++) bw.Write(_bias[i]);

                // priors
                bw.Write(_priors.Length);
                for (int i = 0; i < _priors.Length; i++) bw.Write(_priors[i]);

                // labels by index
                bw.Write(_labelsByIndex.Length);
                for (int i = 0; i < _labelsByIndex.Length; i++) bw.Write(_labelsByIndex[i]);

                // vectors
                bw.Write(_qVectors.Count);
                bw.Write(_proj.ProjDim);
                for (int i = 0; i < _qVectors.Count; i++)
                    bw.Write(_qVectors[i]);
            }

            public static Member Load(BinaryReader br, int[] labelSet, Dictionary<int, int> labelToIndex)
            {
                int inputDim = br.ReadInt32();
                int projDim = br.ReadInt32();
                int hashes = br.ReadInt32();
                int seed = br.ReadInt32();
                int levels = br.ReadInt32();
                int bands = br.ReadInt32();
                int dimsPerBand = br.ReadInt32();
                int maxCand = br.ReadInt32();

                var mopt = new EnsembleMemberOptions
                {
                    ProjectionDim = projDim,
                    HashesPerFeature = hashes,
                    ProjectionSeed = seed,
                    QuantizationLevels = levels,
                    Bands = bands,
                    DimsPerBand = dimsPerBand,
                    MaxCandidates = maxCand
                };

                var mem = new Member(mopt, inputDim, labelSet, labelToIndex);

                int len = br.ReadInt32();
                mem._min = new float[len];
                mem._max = new float[len];
                mem._scale = new float[len];
                mem._bias = new float[len];

                for (int i = 0; i < len; i++) mem._min[i] = br.ReadSingle();
                for (int i = 0; i < len; i++) mem._max[i] = br.ReadSingle();
                for (int i = 0; i < len; i++) mem._scale[i] = br.ReadSingle();
                for (int i = 0; i < len; i++) mem._bias[i] = br.ReadSingle();

                int priLen = br.ReadInt32();
                mem._priors = new double[priLen];
                for (int i = 0; i < priLen; i++) mem._priors[i] = br.ReadDouble();

                int labN = br.ReadInt32();
                mem._labelsByIndex = new int[labN];
                for (int i = 0; i < labN; i++) mem._labelsByIndex[i] = br.ReadInt32();

                int vecCount = br.ReadInt32();
                int vecDim = br.ReadInt32();
                mem._qVectors.Clear();
                mem._qVectors.Capacity = vecCount;

                for (int i = 0; i < vecCount; i++)
                {
                    byte[] v = br.ReadBytes(vecDim);
                    mem._qVectors.Add(v);
                }

                mem._lsh.Build(mem._qVectors);
                return mem;
            }
        }

        private sealed class LocalState : IDisposable
        {
            public readonly Random Rng = new Random(1234567);

            public float[] ProjBuf;
            public byte[] QueryQ;

            public double[] MemberScores;
            public double[] EnsembleScores;

            public int[] TopD2;
            public int[] TopLabelIndex;

            public int[] Mark;
            public int Epoch = 1;
            public List<int> Candidates = new List<int>(8192);

            public LocalState(int labelCount, int k, int maxProjDim, int maxCand)
            {
                ProjBuf = ArrayPool<float>.Shared.Rent(maxProjDim);
                QueryQ = ArrayPool<byte>.Shared.Rent(maxProjDim);

                MemberScores = ArrayPool<double>.Shared.Rent(labelCount);
                EnsembleScores = ArrayPool<double>.Shared.Rent(labelCount);

                TopD2 = ArrayPool<int>.Shared.Rent(Math.Max(1, k));
                TopLabelIndex = ArrayPool<int>.Shared.Rent(Math.Max(1, k));

                // mark size must cover train count; we don't know it here -> grow on demand in CollectCandidates user.
                // We'll allocate a generous array; if too small,we will replace in runtime.
                Mark = new int[Math.Max(1, maxCand * 4)];
            }

            public void EnsureMarkSize(int needed)
            {
                if (Mark.Length >= needed) return;
                Mark = new int[needed];
                Epoch = 1;
            }

            public void Dispose()
            {
                ArrayPool<float>.Shared.Return(ProjBuf);
                ArrayPool<byte>.Shared.Return(QueryQ);

                ArrayPool<double>.Shared.Return(MemberScores);
                ArrayPool<double>.Shared.Return(EnsembleScores);

                ArrayPool<int>.Shared.Return(TopD2);
                ArrayPool<int>.Shared.Return(TopLabelIndex);
            }
        }
    }
}
