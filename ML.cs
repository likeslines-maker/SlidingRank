// ================== NEW ML API ==================
// Namespace:SlidingRank.ML
// Purpose:Unified ML API for float/double,multiclass int,variable feature length
// ================================================

using SlidingRank.FastOps;
using SlidingRank.ML;
using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;

namespace SlidingRank.ML
{
    // ================== ENUM ==================
    // Name:SlidingInputType
    // Purpose:model input type selection
    public enum SlidingInputType
    {
        Float,
        Double
    }

    // ================== INTERFACES ==================
    // Name:ISlidingClassifierModel
    // Purpose:common model metadata and serialization
    [Obfuscation(Exclude = true, Feature = "all")]
    public interface ISlidingClassifierModel
    {
        SlidingInputType InputType { get; }
        int QuantizationLevels { get; }
        bool EnableInterpolation { get; }
        bool EnableNearestNeighbor { get; }
        bool EnableIndexedNN { get; }
        LshConfig LshConfig { get; }
        int FallbackLabel { get; }
        int? ExpectedFeatureCount { get; }
        bool AllowUnseenFeatureCount { get; }

        SlidingClassWeightingMode ClassWeightingMode { get; }
        SlidingPredictionMode PredictionMode { get; }

        void Save(string path);
    }

    [Obfuscation(Exclude = true, Feature = "all")]
    public interface ISlidingClassifierModel<T> : ISlidingClassifierModel where T : struct
    {
        void Train(IEnumerable<(T[] Features, int Label)> data);
        int Predict(T[] features);
        bool TryPredictFast(T[] features, out int label);

        void TrainParallel(IEnumerable<(T[] Features, int Label)> data);
        void TrainParallel(IEnumerable<(T[] Features, int Label)> data, int maxDegreeOfParallelism);

        int[] PredictBatch(T[][] features);
        int[] PredictBatch(T[][] features, bool useFastFirst);
        int[] PredictBatch(T[][] features, bool useFastFirst, bool parallel, int maxDegreeOfParallelism);

        // Добавьте метод EvaluateBatch:
        SlidingBatchMetrics EvaluateBatch(
            T[][] features,
            int[] trueLabels,
            bool useFastFirst = false,
            bool parallel = false,
            int maxDegreeOfParallelism = 1);
    }


    // ================== SLIDING ML ENTRY ==================
    // Name:SlidingML
    // Purpose:preset builders and loaders
    public static class SlidingML
    {
        public static SlidingMLBuilder Balanced()
        {
            return new SlidingMLBuilder(SlidingPreset.Balanced);
        }

        public static SlidingMLBuilder FastEdge()
        {
            return new SlidingMLBuilder(SlidingPreset.FastEdge);
        }

        public static SlidingMLBuilder HighAccuracy()
        {
            return new SlidingMLBuilder(SlidingPreset.HighAccuracy);
        }

        public static ISlidingClassifierModel Load(string path)
        {
            var json = System.IO.File.ReadAllText(path);
            var header = JsonSerializer.Deserialize<ModelHeaderDto>(json);

            if (header == null)
                throw new InvalidOperationException("Failed to read model header.");

            return header.InputType switch
            {
                SlidingInputType.Float => SlidingLookupModelFloat.LoadFromJson(json),
                SlidingInputType.Double => SlidingLookupModelDouble.LoadFromJson(json),
                _ => throw new NotSupportedException("Unknown input type.")
            };
        }

        public static ISlidingClassifierModel<float> LoadFloat(string path)
        {
            return (ISlidingClassifierModel<float>)Load(path);
        }

        public static ISlidingClassifierModel<double> LoadDouble(string path)
        {
            return (ISlidingClassifierModel<double>)Load(path);
        }
    }

    // ================== PRESETS ==================
    // Name:SlidingPreset
    // Purpose:internal preset identifiers
    public enum SlidingPreset
    {
        Balanced,
        FastEdge,
        HighAccuracy
    }

    // ================== BUILDER ==================
    // Name:SlidingMLBuilder
    // Purpose:configurable builder for ML model
    public sealed class SlidingMLBuilder
    {
        private SlidingInputType _inputType = SlidingInputType.Float;

        private int _quantizationLevels;
        private bool _enableInterpolation;
        private bool _enableNearestNeighbor;
        private bool _enableIndexedNN;
        private LshConfig _lshConfig;

        private int _fallbackLabel;
        private int? _expectedFeatureCount;
        private bool _allowUnseenFeatureCount;

        private SlidingClassWeightingMode _classWeightingMode;
        private SlidingPredictionMode _predictionMode;

        private SlidingQuantizationScalingMode _scalingMode = SlidingQuantizationScalingMode.MinMax;
        private double _clipZ = 5.0;

        public SlidingMLBuilder WithQuantizationScaling(
 SlidingQuantizationScalingMode mode,
 double clipZ = 5.0)
        {
            _scalingMode = mode;
            _clipZ = clipZ;
            return this;
        }


        public SlidingMLBuilder(SlidingPreset preset)
        {
            switch (preset)
            {
                case SlidingPreset.FastEdge:
                    _quantizationLevels = 64;
                    _enableInterpolation = false;
                    _enableNearestNeighbor = true;
                    _enableIndexedNN = true;
                    _lshConfig = new LshConfig(bands: 6, dimsPerBand: 4, maxCandidates: 200);
                    _fallbackLabel = 0;
                    _allowUnseenFeatureCount = true;
                    _classWeightingMode = SlidingClassWeightingMode.None;
                    _predictionMode = SlidingPredictionMode.Standard;
                    break;

                case SlidingPreset.HighAccuracy:
                    _quantizationLevels = 256;
                    _enableInterpolation = true;
                    _enableNearestNeighbor = true;
                    _enableIndexedNN = true;
                    _lshConfig = new LshConfig(bands: 8, dimsPerBand: 6, maxCandidates: 2000);
                    _fallbackLabel = 0;
                    _allowUnseenFeatureCount = true;
                    _classWeightingMode = SlidingClassWeightingMode.Balanced;
                    _predictionMode = SlidingPredictionMode.MacroBalanced;
                    break;

                default:
                    _quantizationLevels = 128;
                    _enableInterpolation = true;
                    _enableNearestNeighbor = true;
                    _enableIndexedNN = true;
                    _lshConfig = new LshConfig(bands: 6, dimsPerBand: 4, maxCandidates: 1000);
                    _fallbackLabel = 0;
                    _allowUnseenFeatureCount = true;
                    _classWeightingMode = SlidingClassWeightingMode.Balanced;
                    _predictionMode = SlidingPredictionMode.MacroBalanced;
                    break;
            }
        }

        public SlidingMLBuilder WithInputType(SlidingInputType type)
        {
            _inputType = type;
            return this;
        }

        public SlidingMLBuilder WithQuantizationLevels(int levels)
        {
            if (levels <= 1)
                throw new ArgumentException("Quantization levels must be > 1.");
            _quantizationLevels = levels;
            return this;
        }

        public SlidingMLBuilder WithInterpolation(bool enabled)
        {
            _enableInterpolation = enabled;
            return this;
        }

        public SlidingMLBuilder WithNearestNeighbor(bool enabled)
        {
            _enableNearestNeighbor = enabled;
            return this;
        }

        public SlidingMLBuilder WithIndexedNearestNeighbor(bool enabled, LshConfig? config = null)
        {
            _enableIndexedNN = enabled;
            if (config.HasValue)
                _lshConfig = config.Value;
            return this;
        }

        public SlidingMLBuilder WithFallbackLabel(int label)
        {
            _fallbackLabel = label;
            return this;
        }

        public SlidingMLBuilder WithExpectedFeatureCount(int? featureCount)
        {
            _expectedFeatureCount = featureCount;
            return this;
        }

        public SlidingMLBuilder AllowUnseenFeatureCount(bool allow)
        {
            _allowUnseenFeatureCount = allow;
            return this;
        }

        public SlidingMLBuilder WithClassWeighting(SlidingClassWeightingMode mode)
        {
            _classWeightingMode = mode;
            return this;
        }

        public SlidingMLBuilder WithPredictionMode(SlidingPredictionMode mode)
        {
            _predictionMode = mode;
            return this;
        }

        public ISlidingClassifierModel Build()
        {
            return _inputType switch
            {
                SlidingInputType.Float => BuildFloat(),
                SlidingInputType.Double => BuildDouble(),
                _ => throw new NotSupportedException("Unknown input type.")
            };
        }

        public ISlidingClassifierModel<float> BuildFloat()
        {
            return new SlidingLookupModelFloat(
            _quantizationLevels,
            _enableInterpolation,
            _enableNearestNeighbor,
            _enableIndexedNN,
            _lshConfig,
            _fallbackLabel,
            _expectedFeatureCount,
            _allowUnseenFeatureCount,
            _classWeightingMode,
            _predictionMode,
 _scalingMode,
 _clipZ);
        }

        public ISlidingClassifierModel<double> BuildDouble()
        {
            return new SlidingLookupModelDouble(
            _quantizationLevels,
            _enableInterpolation,
            _enableNearestNeighbor,
            _enableIndexedNN,
            _lshConfig,
            _fallbackLabel,
            _expectedFeatureCount,
            _allowUnseenFeatureCount,
            _classWeightingMode,
            _predictionMode,
 _scalingMode,
 _clipZ);
        }
    }


    // ================== MODEL:FLOAT ==================
    // Name:SlidingLookupModelFloat
    // Purpose:float[] multiclass lookup model with variable length
    public sealed partial class SlidingLookupModelFloat : ISlidingClassifierModel<float>
    {
        public SlidingInputType InputType => SlidingInputType.Float;

        public int QuantizationLevels { get; }
        public bool EnableInterpolation { get; }
        public bool EnableNearestNeighbor { get; }
        public bool EnableIndexedNN { get; }
        public LshConfig LshConfig { get; }
        public int FallbackLabel { get; }
        public int? ExpectedFeatureCount { get; }
        public bool AllowUnseenFeatureCount { get; }

        public SlidingClassWeightingMode ClassWeightingMode { get; }
        public SlidingPredictionMode PredictionMode { get; }

        private readonly Dictionary<int, LengthDataFloat> _lengthData;
        private readonly object _lengthDataLock = new object();


        public SlidingQuantizationScalingMode QuantizationScalingMode { get; }
        public double QuantizationClipZ { get; }


        public SlidingLookupModelFloat(
        int quantizationLevels,
        bool enableInterpolation,
        bool enableNearestNeighbor,
        bool enableIndexedNN,
        LshConfig lshConfig,
        int fallbackLabel,
        int? expectedFeatureCount,
        bool allowUnseenFeatureCount,
        SlidingClassWeightingMode classWeightingMode,
        SlidingPredictionMode predictionMode,
        SlidingQuantizationScalingMode scalingMode,
double clipZ)
        {
            QuantizationLevels = quantizationLevels;
            EnableInterpolation = enableInterpolation;
            EnableNearestNeighbor = enableNearestNeighbor;
            EnableIndexedNN = enableIndexedNN;
            LshConfig = lshConfig;
            FallbackLabel = fallbackLabel;
            ExpectedFeatureCount = expectedFeatureCount;
            AllowUnseenFeatureCount = allowUnseenFeatureCount;
            ClassWeightingMode = classWeightingMode;
            PredictionMode = predictionMode;

            QuantizationScalingMode = scalingMode;
            QuantizationClipZ = clipZ;

            _lengthData = new Dictionary<int, LengthDataFloat>();
        }



        public void Train(IEnumerable<(float[] Features, int Label)> data)
        {
            TrainParallel(data, Environment.ProcessorCount);
        }

        public void TrainParallel(IEnumerable<(float[] Features, int Label)> data)
        {
            TrainParallel(data, Environment.ProcessorCount);
        }

        public void TrainParallel(IEnumerable<(float[] Features, int Label)> data, int maxDegreeOfParallelism)
        {
            if (data == null)
                throw new ArgumentNullException(nameof(data));

            var list = data.ToList();
            if (list.Count == 0)
                return;

            var groups = list.GroupBy(x => x.Features.Length).ToList();

            if (groups.Count == 1)
            {
                ProcessGroupParallelFloat(groups[0], maxDegreeOfParallelism);
                return;
            }

            var options = new ParallelOptions
            {
                MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism)
            };

            Parallel.ForEach(groups, options, group =>
            {
                ProcessGroupParallelFloat(group, maxDegreeOfParallelism);
            });
        }

        private void ProcessGroupParallelFloat(IGrouping<int, (float[] Features, int Label)> group, int maxDegreeOfParallelism)
        {
            int length = group.Key;

            if (ExpectedFeatureCount.HasValue && ExpectedFeatureCount.Value != length)
                throw new ArgumentException($"Feature length mismatch. Expected {ExpectedFeatureCount.Value},got {length}");

            var samples = group.ToArray();
            int total = samples.Length;

            var lengthData = new LengthDataFloat(length, QuantizationLevels, ClassWeightingMode, PredictionMode);

            BuildMinMaxParallelFloat(samples, lengthData, maxDegreeOfParallelism);
            if (QuantizationScalingMode == SlidingQuantizationScalingMode.MeanStdClip)
            {
                RobustQuantization.ApplyMeanStdClipFloat(samples, lengthData, QuantizationClipZ, maxDegreeOfParallelism);
            }
            lengthData.BuildQuantizationParameters();

            bool storeSamples = EnableNearestNeighbor || EnableIndexedNN;

            ThreadPool.SetMinThreads(maxDegreeOfParallelism, maxDegreeOfParallelism);

            var locals = new ConcurrentBag<WorkerAccumulatorFloat>();

            var options = new ParallelOptions
            {
                MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism)
            };

            Parallel.For(0, total, options,
            () =>
            {
                int[] buffer = ArrayPool<int>.Shared.Rent(length);
                var acc = new WorkerAccumulatorFloat(storeSamples, total, length);
                return new LocalStateFloat(buffer, acc);
            },
            (i, state, local) =>
            {
                var sample = samples[i];

                Span<int> q = local.Buffer.AsSpan(0, length);
                lengthData.QuantizeToSpan(sample.Features, q);

                ulong key = HashKey(q);

                local.Acc.AddCountOnly(key, sample.Label);
                local.Acc.SetSample(i, q, sample.Label);

                return local;
            },
            local =>
            {
                locals.Add(local.Acc);
                ArrayPool<int>.Shared.Return(local.Buffer);
            });

            MergeLocalCountsDeterministicFloat(locals, lengthData, total);

            if (EnableInterpolation)
            {
                AddInterpolationEntriesFloat(samples.ToList(), lengthData);
            }

            lengthData.FinalizeTraining();

            if (EnableIndexedNN)
            {
                lengthData.BuildLshIndex(LshConfig);
            }

            lock (_lengthDataLock)
            {
                _lengthData[length] = lengthData;
            }
        }

        private static void BuildMinMaxParallelFloat(
        (float[] Features, int Label)[] samples,
        LengthDataFloat lengthData,
        int maxDegreeOfParallelism)
        {
            int length = lengthData.Length;

            var options = new ParallelOptions
            {
                MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism)
            };

            var localMins = new ConcurrentBag<float[]>();
            var localMaxs = new ConcurrentBag<float[]>();

            Parallel.For(0, samples.Length, options,
            () =>
            {
                var min = new float[length];
                var max = new float[length];
                for (int i = 0; i < length; i++)
                {
                    min[i] = float.PositiveInfinity;
                    max[i] = float.NegativeInfinity;
                }
                return (min, max);
            },
            (i, state, local) =>
            {
                var f = samples[i].Features;
                for (int k = 0; k < length; k++)
                {
                    float v = f[k];
                    if (float.IsNaN(v)) v = 0;
                    if (v < local.min[k]) local.min[k] = v;
                    if (v > local.max[k]) local.max[k] = v;
                }
                return local;
            },
            local =>
            {
                localMins.Add(local.min);
                localMaxs.Add(local.max);
            });

            var minGlobal = new float[length];
            var maxGlobal = new float[length];

            for (int i = 0; i < length; i++)
            {
                minGlobal[i] = float.PositiveInfinity;
                maxGlobal[i] = float.NegativeInfinity;
            }

            foreach (var m in localMins)
                for (int i = 0; i < length; i++)
                    if (m[i] < minGlobal[i]) minGlobal[i] = m[i];

            foreach (var m in localMaxs)
                for (int i = 0; i < length; i++)
                    if (m[i] > maxGlobal[i]) maxGlobal[i] = m[i];

            for (int i = 0; i < length; i++)
            {
                if (minGlobal[i] == float.PositiveInfinity || maxGlobal[i] == float.NegativeInfinity)
                {
                    minGlobal[i] = 0;
                    maxGlobal[i] = 0;
                }
            }

            lengthData.Min = minGlobal;
            lengthData.Max = maxGlobal;
        }

        private static void MergeLocalCountsDeterministicFloat(
        ConcurrentBag<WorkerAccumulatorFloat> localsBag,
        LengthDataFloat lengthData,
        int total)
        {
            var locals = localsBag.ToArray();

            foreach (var local in locals)
            {
                foreach (var kv in local.LabelCounts)
                {
                    if (!lengthData.LabelCounts.TryGetValue(kv.Key, out var map))
                    {
                        map = new Dictionary<int, int>();
                        lengthData.LabelCounts[kv.Key] = map;
                    }

                    foreach (var p in kv.Value)
                    {
                        if (map.TryGetValue(p.Key, out int c))
                            map[p.Key] = c + p.Value;
                        else
                            map[p.Key] = p.Value;
                    }
                }
            }

            if (locals.Length == 0)
                return;

            int[][]? quantizedByIndex = null;
            int[]? labelsByIndex = null;

            foreach (var local in locals)
            {
                if (local.QuantizedByIndex != null && local.LabelsByIndex != null)
                {
                    if (quantizedByIndex == null)
                    {
                        quantizedByIndex = new int[total][];
                        labelsByIndex = new int[total];
                    }

                    for (int i = 0; i < total; i++)
                    {
                        if (local.QuantizedByIndex[i] != null)
                        {
                            quantizedByIndex[i] = local.QuantizedByIndex[i];
                            labelsByIndex![i] = local.LabelsByIndex[i];
                        }
                    }
                }
            }

            if (quantizedByIndex != null && labelsByIndex != null)
            {
                for (int i = 0; i < total; i++)
                {
                    var q = quantizedByIndex[i];
                    if (q != null)
                    {
                        lengthData.QuantizedFeatures.Add(q);
                        lengthData.Labels.Add(labelsByIndex[i]);
                    }
                }
            }
        }

        public bool TryPredictFast(float[] features, out int label)
        {
            label = FallbackLabel;

            if (features == null)
                return false;

            if (ExpectedFeatureCount.HasValue && ExpectedFeatureCount.Value != features.Length)
                return false;

            if (!_lengthData.TryGetValue(features.Length, out var lengthData))
                return false;

            int[] rented = ArrayPool<int>.Shared.Rent(features.Length);

            try
            {
                Span<int> q = rented.AsSpan(0, features.Length);
                lengthData.QuantizeToSpan(features, q);
                ulong key = HashKey(q);

                return lengthData.Table.TryGetValue(key, out label);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(rented);
            }
        }

        public int Predict(float[] features)
        {
            if (TryPredictFast(features, out var label))
                return label;

            if (!EnableNearestNeighbor)
                return FallbackLabel;

            if (features == null)
                return FallbackLabel;

            if (ExpectedFeatureCount.HasValue && ExpectedFeatureCount.Value != features.Length)
                return FallbackLabel;

            if (!_lengthData.TryGetValue(features.Length, out var lengthData))
                return FallbackLabel;

            int[] rented = ArrayPool<int>.Shared.Rent(features.Length);

            try
            {
                Span<int> q = rented.AsSpan(0, features.Length);
                lengthData.QuantizeToSpan(features, q);

                return lengthData.FindNearestLabelSimd(q, EnableIndexedNN, LshConfig, rented);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(rented);
            }
        }

        public int[] PredictBatch(float[][] features)
        {
            return PredictBatch(features, useFastFirst: false, parallel: false, maxDegreeOfParallelism: 1);
        }

        public int[] PredictBatch(float[][] features, bool useFastFirst)
        {
            return PredictBatch(features, useFastFirst, parallel: false, maxDegreeOfParallelism: 1);
        }

        public int[] PredictBatch(float[][] features, bool useFastFirst, bool parallel, int maxDegreeOfParallelism)
        {
            if (features == null)
                throw new ArgumentNullException(nameof(features));

            int[] results = new int[features.Length];

            if (!parallel || features.Length == 0)
            {
                int[] buffer = ArrayPool<int>.Shared.Rent(GetMaxFeatureLength(features));
                int[] tmp = ArrayPool<int>.Shared.Rent(GetMaxFeatureLength(features));
                try
                {
                    for (int i = 0; i < features.Length; i++)
                    {
                        results[i] = PredictWithBufferFast(features[i], buffer, tmp, useFastFirst);
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(buffer);
                    ArrayPool<int>.Shared.Return(tmp);
                }
                return results;
            }

            var options = new ParallelOptions
            {
                MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism)
            };

            Parallel.For(0, features.Length, options,
            () =>
            {
                int[] buffer = ArrayPool<int>.Shared.Rent(GetMaxFeatureLength(features));
                int[] tmp = ArrayPool<int>.Shared.Rent(GetMaxFeatureLength(features));
                return (buffer, tmp);
            },
            (i, state, local) =>
            {
                results[i] = PredictWithBufferFast(features[i], local.buffer, local.tmp, useFastFirst);
                return local;
            },
            local =>
            {
                ArrayPool<int>.Shared.Return(local.buffer);
                ArrayPool<int>.Shared.Return(local.tmp);
            });

            return results;
        }

        private int PredictWithBufferFast(float[] features, int[] buffer, int[] tmp, bool useFastFirst)
        {
            if (features == null) return FallbackLabel;

            if (ExpectedFeatureCount.HasValue && ExpectedFeatureCount.Value != features.Length)
                return FallbackLabel;

            if (!_lengthData.TryGetValue(features.Length, out var lengthData))
                return FallbackLabel;

            Span<int> q = buffer.AsSpan(0, features.Length);
            lengthData.QuantizeToSpan(features, q);

            ulong key = HashKey(q);
            if (useFastFirst && lengthData.Table.TryGetValue(key, out int label))
                return label;

            if (!EnableNearestNeighbor)
                return FallbackLabel;

            return lengthData.FindNearestLabelSimd(q, EnableIndexedNN, LshConfig, tmp);
        }

        private static int GetMaxFeatureLength(float[][] features)
        {
            int max = 0;
            for (int i = 0; i < features.Length; i++)
                if (features[i] != null && features[i].Length > max)
                    max = features[i].Length;
            return Math.Max(1, max);
        }

        public SlidingBatchMetrics EvaluateBatch(
        float[][] features,
        int[] trueLabels,
        bool useFastFirst = false,
        bool parallel = false,
        int maxDegreeOfParallelism = 1)
        {
            if (features == null) throw new ArgumentNullException(nameof(features));
            if (trueLabels == null) throw new ArgumentNullException(nameof(trueLabels));

            if (features.Length != trueLabels.Length)
                throw new ArgumentException("Features and trueLabels arrays must have the same length.");

            int[] predicted = PredictBatch(features, useFastFirst, parallel, maxDegreeOfParallelism);

            return SlidingBatchEvaluator.EvaluatePredictions(predicted, trueLabels);
        }

        public void Save(string path)
        {
            var dto = ModelDtoFloat.FromModel(this);
            var json = JsonSerializer.Serialize(dto, new JsonSerializerOptions
            {
                WriteIndented = true,
                IncludeFields = true
            });
            System.IO.File.WriteAllText(path, json);
        }

        internal static SlidingLookupModelFloat LoadFromJson(string json)
        {
            var dto = JsonSerializer.Deserialize<ModelDtoFloat>(json);
            if (dto == null)
                throw new InvalidOperationException("Failed to load model.");

            // Backward compatibility:
            var scalingMode = dto.QuantizationScalingMode; // если поля не было в старом JSON => default(enum)=MinMax
            var clipZ = dto.QuantizationClipZ;
            if (clipZ <= 0) clipZ = 5.0;

            var model = new SlidingLookupModelFloat(
            dto.QuantizationLevels,
            dto.EnableInterpolation,
            dto.EnableNearestNeighbor,
            dto.EnableIndexedNN,
            dto.LshConfig,
            dto.FallbackLabel,
            dto.ExpectedFeatureCount,
            dto.AllowUnseenFeatureCount,
            dto.ClassWeightingMode,
            dto.PredictionMode,
            scalingMode,
            clipZ);

            foreach (var lenEntry in dto.LengthEntries)
            {
                var ld = new LengthDataFloat(lenEntry.Length, dto.QuantizationLevels, dto.ClassWeightingMode, dto.PredictionMode);
                ld.Min = lenEntry.Min.ToArray();
                ld.Max = lenEntry.Max.ToArray();
                ld.BuildQuantizationParameters();

                foreach (var kv in lenEntry.TableEntries)
                    ld.Table[kv.Key] = kv.Value;

                if (lenEntry.LabelCounts != null)
                {
                    foreach (var entry in lenEntry.LabelCounts)
                    {
                        var map = new Dictionary<int, int>();
                        foreach (var p in entry.Pairs)
                            map[p.Label] = p.Count;
                        ld.LabelCounts[entry.Key] = map;
                    }
                }

                if (lenEntry.QuantizedFeatures != null && lenEntry.Labels != null)
                {
                    for (int i = 0; i < lenEntry.QuantizedFeatures.Count; i++)
                    {
                        ld.QuantizedFeatures.Add(lenEntry.QuantizedFeatures[i]);
                        ld.Labels.Add(lenEntry.Labels[i]);
                    }
                }

                ld.RebuildClassWeightsFromLabels();
                ld.RebuildTableFromCounts();

                if (dto.EnableIndexedNN)
                    ld.BuildLshIndex(dto.LshConfig);

                model._lengthData[ld.Length] = ld;
            }

            return model;
        }

        internal IEnumerable<LengthEntryFloat> ExportLengthEntries()
        {
            foreach (var kv in _lengthData)
                yield return LengthEntryFloat.FromLengthData(kv.Value);
        }

        private static ulong HashKey(ReadOnlySpan<int> quantized)
        {
            ulong hash = 14695981039346656037UL;
            for (int i = 0; i < quantized.Length; i++)
            {
                hash ^= (ulong)quantized[i];
                hash *= 1099511628211UL;
            }
            return hash;
        }

        private void AddInterpolationEntriesFloat(
        List<(float[] Features, int Label)> data,
        LengthDataFloat lengthData)
        {
            int limit = Math.Min(1000, data.Count);

            for (int i = 0; i < limit; i++)
            {
                for (int j = i + 1; j < limit; j++)
                {
                    if (data[i].Label != data[j].Label)
                        continue;

                    var a = data[i].Features;
                    var b = data[j].Features;

                    var mid = new float[a.Length];
                    for (int k = 0; k < a.Length; k++)
                        mid[k] = (a[k] + b[k]) * 0.5f;

                    lengthData.AddSample(mid, data[i].Label);
                }
            }
        }

        // ================== INTERNAL DATA ==================
        internal sealed partial class LengthDataFloat
        {
            public int Length { get; }
            public int Levels { get; }

            public float[] Min { get; set; }
            public float[] Max { get; set; }

            public float[] Scale { get; private set; }
            public float[] Bias { get; private set; }

            public Dictionary<ulong, int> Table { get; }
            public Dictionary<ulong, Dictionary<int, int>> LabelCounts { get; }
            public List<int[]> QuantizedFeatures { get; }
            public List<int> Labels { get; }
            public Dictionary<int, double> ClassWeights { get; }

            private readonly SlidingClassWeightingMode _weightingMode;
            private readonly SlidingPredictionMode _predictionMode;

            private LshIndex? _lshIndex;

            public LengthDataFloat(int length, int levels, SlidingClassWeightingMode weightingMode, SlidingPredictionMode predictionMode)
            {
                Length = length;
                Levels = levels;

                Min = new float[length];
                Max = new float[length];
                Scale = new float[length];
                Bias = new float[length];

                Table = new Dictionary<ulong, int>();
                LabelCounts = new Dictionary<ulong, Dictionary<int, int>>();
                QuantizedFeatures = new List<int[]>();
                Labels = new List<int>();
                ClassWeights = new Dictionary<int, double>();

                _weightingMode = weightingMode;
                _predictionMode = predictionMode;
            }

            public void BuildQuantizationParameters()
            {
                for (int i = 0; i < Length; i++)
                {
                    float range = Max[i] - Min[i];
                    if (range > 0)
                    {
                        Scale[i] = (Levels - 1) / range;
                        Bias[i] = -Min[i] * Scale[i];
                    }
                    else
                    {
                        Scale[i] = 0;
                        Bias[i] = (Levels - 1) * 0.5f;
                    }
                }
            }

            public void AddSample(float[] features, int label)
            {
                var q = Quantize(features);
                ulong key = HashKey(q);

                if (!LabelCounts.TryGetValue(key, out var map))
                {
                    map = new Dictionary<int, int>();
                    LabelCounts[key] = map;
                }

                if (map.TryGetValue(label, out int count))
                    map[label] = count + 1;
                else
                    map[label] = 1;

                QuantizedFeatures.Add(q);
                Labels.Add(label);
            }

            public void FinalizeTraining()
            {
                RebuildClassWeightsFromLabels();
                RebuildTableFromCounts();
            }

            public void RebuildClassWeightsFromLabels()
            {
                ClassWeights.Clear();

                if (Labels.Count == 0)
                    return;

                var counts = new Dictionary<int, int>();
                foreach (var l in Labels)
                {
                    if (counts.TryGetValue(l, out int c))
                        counts[l] = c + 1;
                    else
                        counts[l] = 1;
                }

                int total = Labels.Count;
                int classes = counts.Count;

                foreach (var kv in counts)
                {
                    double weight = 1.0;

                    if (_weightingMode == SlidingClassWeightingMode.InverseFrequency)
                        weight = 1.0 / kv.Value;
                    else if (_weightingMode == SlidingClassWeightingMode.Balanced)
                        weight = (double)total / (classes * kv.Value);

                    ClassWeights[kv.Key] = weight;
                }
            }

            public void RebuildTableFromCounts()
            {
                Table.Clear();

                foreach (var kv in LabelCounts)
                {
                    int bestLabel = int.MaxValue;
                    double bestScore = double.NegativeInfinity;

                    foreach (var lc in kv.Value.OrderBy(p => p.Key))
                    {
                        double weight = 1.0;
                        if (ClassWeights.TryGetValue(lc.Key, out var w))
                            weight = w;

                        double score = lc.Value;
                        if (_weightingMode != SlidingClassWeightingMode.None || _predictionMode == SlidingPredictionMode.MacroBalanced)
                            score = lc.Value * weight;

                        if (score > bestScore || (score == bestScore && lc.Key < bestLabel))
                        {
                            bestScore = score;
                            bestLabel = lc.Key;
                        }
                    }

                    if (bestLabel == int.MaxValue)
                        bestLabel = 0;

                    Table[kv.Key] = bestLabel;
                }
            }

            public int FindNearestLabelSimd(
 ReadOnlySpan<int> query,
 bool useLsh,
 LshConfig config,
 int[] tmpBuffer)
            {
                if (QuantizedFeatures.Count == 0)
                    return 0;

                int nAll = QuantizedFeatures.Count;

                int maxCand = config.MaxCandidates;
                if (maxCand <= 0) maxCand = 1;
                if (maxCand > nAll) maxCand = nAll;

                List<int>? candidates = null;
                if (useLsh && _lshIndex != null)
                {
                    candidates = _lshIndex.Query(query, maxCand);
                }

                double bestScore = double.PositiveInfinity;
                int bestLabel = int.MaxValue;

                // deterministic per-query RNG
                uint rng = Hash32(query);

                if (candidates != null && candidates.Count > 0)
                {
                    int count = candidates.Count;
                    if (count > maxCand) count = maxCand;

                    for (int i = 0; i < count; i++)
                    {
                        int id = candidates[i];
                        var vec = QuantizedFeatures[id];
                        if (vec == null) continue;

                        int dist = SimdDistance.SumSquared(vec, query);

                        int label = Labels[id];
                        double weight = 1.0;

                        if (_predictionMode == SlidingPredictionMode.MacroBalanced &&
                        ClassWeights.TryGetValue(label, out var w))
                            weight = w;

                        double score = dist / weight;

                        if (score < bestScore || (score == bestScore && label < bestLabel))
                        {
                            bestScore = score;
                            bestLabel = label;
                            if (bestScore == 0) break;
                        }
                    }
                }
                else
                {
                    // SAFE fallback:random subset,NO full scan
                    for (int t = 0; t < maxCand; t++)
                    {
                        int id = NextIndex(ref rng, nAll);
                        var vec = QuantizedFeatures[id];
                        if (vec == null) continue;

                        int dist = SimdDistance.SumSquared(vec, query);

                        int label = Labels[id];
                        double weight = 1.0;

                        if (_predictionMode == SlidingPredictionMode.MacroBalanced &&
                        ClassWeights.TryGetValue(label, out var w))
                            weight = w;

                        double score = dist / weight;

                        if (score < bestScore || (score == bestScore && label < bestLabel))
                        {
                            bestScore = score;
                            bestLabel = label;
                            if (bestScore == 0) break;
                        }
                    }
                }

                if (bestLabel == int.MaxValue)
                    bestLabel = 0;

                return bestLabel;
            }




            public int[] Quantize(float[] features)
            {
                var q = new int[Length];
                QuantizeToSpan(features, q);
                return q;
            }

            public void QuantizeToSpan(float[] features, Span<int> q)
            {
                for (int i = 0; i < Length; i++)
                {
                    float v = features[i];
                    if (float.IsNaN(v)) v = 0;

                    float s = Scale[i];
                    float b = Bias[i];

                    int qi;
                    if (s == 0)
                        qi = (Levels - 1) / 2;
                    else
                        qi = (int)MathF.Round(v * s + b);

                    if (qi < 0) qi = 0;
                    if (qi > Levels - 1) qi = Levels - 1;

                    q[i] = qi;
                }
            }

            public void BuildLshIndex(LshConfig config)
            {
                _lshIndex = new LshIndex(Length, config.Bands, config.DimsPerBand, config.Seed);
                _lshIndex.Build(QuantizedFeatures);
            }
        }

        // ====== LOCAL STATE + ACCUMULATOR ======
        private sealed class LocalStateFloat
        {
            public int[] Buffer { get; }
            public WorkerAccumulatorFloat Acc { get; }

            public LocalStateFloat(int[] buffer, WorkerAccumulatorFloat acc)
            {
                Buffer = buffer;
                Acc = acc;
            }
        }

        private sealed class WorkerAccumulatorFloat
        {
            public Dictionary<ulong, Dictionary<int, int>> LabelCounts { get; }

            public int[][]? QuantizedByIndex { get; }
            public int[]? LabelsByIndex { get; }

            private readonly bool _storeSamples;
            private readonly int _total;
            private readonly int _length;

            public WorkerAccumulatorFloat(bool storeSamples, int total, int length)
            {
                _storeSamples = storeSamples;
                _total = total;
                _length = length;

                LabelCounts = new Dictionary<ulong, Dictionary<int, int>>();

                if (_storeSamples)
                {
                    QuantizedByIndex = new int[_total][];
                    LabelsByIndex = new int[_total];
                }
            }

            public void AddCountOnly(ulong key, int label)
            {
                if (!LabelCounts.TryGetValue(key, out var map))
                {
                    map = new Dictionary<int, int>();
                    LabelCounts[key] = map;
                }

                if (map.TryGetValue(label, out int count))
                    map[label] = count + 1;
                else
                    map[label] = 1;
            }

            public void SetSample(int index, ReadOnlySpan<int> q, int label)
            {
                if (!_storeSamples || QuantizedByIndex == null || LabelsByIndex == null)
                    return;

                int[] copy = new int[_length];
                q.CopyTo(copy);
                QuantizedByIndex[index] = copy;
                LabelsByIndex[index] = label;
            }
        }
    }



    // ================== MODEL:DOUBLE ==================
    // Name:SlidingLookupModelDouble
    // Purpose:double[] multiclass lookup model with variable length
    public sealed partial class SlidingLookupModelDouble : ISlidingClassifierModel<double>
    {
        public SlidingInputType InputType => SlidingInputType.Double;

        public int QuantizationLevels { get; }
        public bool EnableInterpolation { get; }
        public bool EnableNearestNeighbor { get; }
        public bool EnableIndexedNN { get; }
        public LshConfig LshConfig { get; }
        public int FallbackLabel { get; }
        public int? ExpectedFeatureCount { get; }
        public bool AllowUnseenFeatureCount { get; }

        public SlidingClassWeightingMode ClassWeightingMode { get; }
        public SlidingPredictionMode PredictionMode { get; }

        private readonly Dictionary<int, LengthDataDouble> _lengthData;
        private readonly object _lengthDataLock = new object();

        public SlidingQuantizationScalingMode QuantizationScalingMode { get; }
        public double QuantizationClipZ { get; }

        public SlidingLookupModelDouble(
        int quantizationLevels,
        bool enableInterpolation,
        bool enableNearestNeighbor,
        bool enableIndexedNN,
        LshConfig lshConfig,
        int fallbackLabel,
        int? expectedFeatureCount,
        bool allowUnseenFeatureCount,
        SlidingClassWeightingMode classWeightingMode,
        SlidingPredictionMode predictionMode,
        SlidingQuantizationScalingMode scalingMode,
double clipZ)
        {
            QuantizationLevels = quantizationLevels;
            EnableInterpolation = enableInterpolation;
            EnableNearestNeighbor = enableNearestNeighbor;
            EnableIndexedNN = enableIndexedNN;
            LshConfig = lshConfig;
            FallbackLabel = fallbackLabel;
            ExpectedFeatureCount = expectedFeatureCount;
            AllowUnseenFeatureCount = allowUnseenFeatureCount;
            ClassWeightingMode = classWeightingMode;
            PredictionMode = predictionMode;

            QuantizationScalingMode = scalingMode;
            QuantizationClipZ = clipZ;

            _lengthData = new Dictionary<int, LengthDataDouble>();
        }

        public void Train(IEnumerable<(double[] Features, int Label)> data)
        {
            TrainParallel(data, Environment.ProcessorCount);
        }

        public void TrainParallel(IEnumerable<(double[] Features, int Label)> data)
        {
            TrainParallel(data, Environment.ProcessorCount);
        }

        public void TrainParallel(IEnumerable<(double[] Features, int Label)> data, int maxDegreeOfParallelism)
        {
            if (data == null)
                throw new ArgumentNullException(nameof(data));

            var list = data.ToList();
            if (list.Count == 0)
                return;

            var groups = list.GroupBy(x => x.Features.Length).ToList();

            if (groups.Count == 1)
            {
                ProcessGroupParallelDouble(groups[0], maxDegreeOfParallelism);
                return;
            }

            var options = new ParallelOptions
            {
                MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism)
            };

            Parallel.ForEach(groups, options, group =>
            {
                ProcessGroupParallelDouble(group, maxDegreeOfParallelism);
            });
        }

        private void ProcessGroupParallelDouble(IGrouping<int, (double[] Features, int Label)> group, int maxDegreeOfParallelism)
        {
            int length = group.Key;

            if (ExpectedFeatureCount.HasValue && ExpectedFeatureCount.Value != length)
                throw new ArgumentException($"Feature length mismatch. Expected {ExpectedFeatureCount.Value},got {length}");

            var samples = group.ToArray();
            int total = samples.Length;

            var lengthData = new LengthDataDouble(length, QuantizationLevels, ClassWeightingMode, PredictionMode);

            BuildMinMaxParallelDouble(samples, lengthData, maxDegreeOfParallelism);
            if (QuantizationScalingMode == SlidingQuantizationScalingMode.MeanStdClip)
            {
                RobustQuantization.ApplyMeanStdClipDouble(samples, lengthData, QuantizationClipZ, maxDegreeOfParallelism);
            }
            lengthData.BuildQuantizationParameters();

            bool storeSamples = EnableNearestNeighbor || EnableIndexedNN;

            ThreadPool.SetMinThreads(maxDegreeOfParallelism, maxDegreeOfParallelism);

            var locals = new ConcurrentBag<WorkerAccumulatorDouble>();

            var options = new ParallelOptions
            {
                MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism)
            };

            Parallel.For(0, total, options,
            () =>
            {
                int[] buffer = ArrayPool<int>.Shared.Rent(length);
                var acc = new WorkerAccumulatorDouble(storeSamples, total, length);
                return new LocalStateDouble(buffer, acc);
            },
            (i, state, local) =>
            {
                var sample = samples[i];

                Span<int> q = local.Buffer.AsSpan(0, length);
                lengthData.QuantizeToSpan(sample.Features, q);

                ulong key = HashKey(q);

                local.Acc.AddCountOnly(key, sample.Label);
                local.Acc.SetSample(i, q, sample.Label);

                return local;
            },
            local =>
            {
                locals.Add(local.Acc);
                ArrayPool<int>.Shared.Return(local.Buffer);
            });

            MergeLocalCountsDeterministicDouble(locals, lengthData, total);

            if (EnableInterpolation)
            {
                AddInterpolationEntriesDouble(samples.ToList(), lengthData);
            }

            lengthData.FinalizeTraining();

            if (EnableIndexedNN)
            {
                lengthData.BuildLshIndex(LshConfig);
            }

            lock (_lengthDataLock)
            {
                _lengthData[length] = lengthData;
            }
        }

        private static void BuildMinMaxParallelDouble(
        (double[] Features, int Label)[] samples,
        LengthDataDouble lengthData,
        int maxDegreeOfParallelism)
        {
            int length = lengthData.Length;

            var options = new ParallelOptions
            {
                MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism)
            };

            var localMins = new ConcurrentBag<double[]>();
            var localMaxs = new ConcurrentBag<double[]>();

            Parallel.For(0, samples.Length, options,
            () =>
            {
                var min = new double[length];
                var max = new double[length];
                for (int i = 0; i < length; i++)
                {
                    min[i] = double.PositiveInfinity;
                    max[i] = double.NegativeInfinity;
                }
                return (min, max);
            },
            (i, state, local) =>
            {
                var f = samples[i].Features;
                for (int k = 0; k < length; k++)
                {
                    double v = f[k];
                    if (double.IsNaN(v)) v = 0;
                    if (v < local.min[k]) local.min[k] = v;
                    if (v > local.max[k]) local.max[k] = v;
                }
                return local;
            },
            local =>
            {
                localMins.Add(local.min);
                localMaxs.Add(local.max);
            });

            var minGlobal = new double[length];
            var maxGlobal = new double[length];

            for (int i = 0; i < length; i++)
            {
                minGlobal[i] = double.PositiveInfinity;
                maxGlobal[i] = double.NegativeInfinity;
            }

            foreach (var m in localMins)
                for (int i = 0; i < length; i++)
                    if (m[i] < minGlobal[i]) minGlobal[i] = m[i];

            foreach (var m in localMaxs)
                for (int i = 0; i < length; i++)
                    if (m[i] > maxGlobal[i]) maxGlobal[i] = m[i];

            for (int i = 0; i < length; i++)
            {
                if (double.IsInfinity(minGlobal[i]) || double.IsInfinity(maxGlobal[i]))
                {
                    minGlobal[i] = 0;
                    maxGlobal[i] = 0;
                }
            }

            lengthData.Min = minGlobal;
            lengthData.Max = maxGlobal;
        }

        private static void MergeLocalCountsDeterministicDouble(
        ConcurrentBag<WorkerAccumulatorDouble> localsBag,
        LengthDataDouble lengthData,
        int total)
        {
            var locals = localsBag.ToArray();

            foreach (var local in locals)
            {
                foreach (var kv in local.LabelCounts)
                {
                    if (!lengthData.LabelCounts.TryGetValue(kv.Key, out var map))
                    {
                        map = new Dictionary<int, int>();
                        lengthData.LabelCounts[kv.Key] = map;
                    }

                    foreach (var p in kv.Value)
                    {
                        if (map.TryGetValue(p.Key, out int c))
                            map[p.Key] = c + p.Value;
                        else
                            map[p.Key] = p.Value;
                    }
                }
            }

            if (locals.Length == 0)
                return;

            int[][]? quantizedByIndex = null;
            int[]? labelsByIndex = null;

            foreach (var local in locals)
            {
                if (local.QuantizedByIndex != null && local.LabelsByIndex != null)
                {
                    if (quantizedByIndex == null)
                    {
                        quantizedByIndex = new int[total][];
                        labelsByIndex = new int[total];
                    }

                    for (int i = 0; i < total; i++)
                    {
                        if (local.QuantizedByIndex[i] != null)
                        {
                            quantizedByIndex[i] = local.QuantizedByIndex[i];
                            labelsByIndex![i] = local.LabelsByIndex[i];
                        }
                    }
                }
            }

            if (quantizedByIndex != null && labelsByIndex != null)
            {
                for (int i = 0; i < total; i++)
                {
                    var q = quantizedByIndex[i];
                    if (q != null)
                    {
                        lengthData.QuantizedFeatures.Add(q);
                        lengthData.Labels.Add(labelsByIndex[i]);
                    }
                }
            }
        }

        public bool TryPredictFast(double[] features, out int label)
        {
            label = FallbackLabel;

            if (features == null)
                return false;

            if (ExpectedFeatureCount.HasValue && ExpectedFeatureCount.Value != features.Length)
                return false;

            if (!_lengthData.TryGetValue(features.Length, out var lengthData))
                return false;

            int[] rented = ArrayPool<int>.Shared.Rent(features.Length);

            try
            {
                Span<int> q = rented.AsSpan(0, features.Length);
                lengthData.QuantizeToSpan(features, q);
                ulong key = HashKey(q);

                return lengthData.Table.TryGetValue(key, out label);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(rented);
            }
        }

        public int Predict(double[] features)
        {
            if (TryPredictFast(features, out var label))
                return label;

            if (!EnableNearestNeighbor)
                return FallbackLabel;

            if (features == null)
                return FallbackLabel;

            if (ExpectedFeatureCount.HasValue && ExpectedFeatureCount.Value != features.Length)
                return FallbackLabel;

            if (!_lengthData.TryGetValue(features.Length, out var lengthData))
                return FallbackLabel;

            int[] rented = ArrayPool<int>.Shared.Rent(features.Length);

            try
            {
                Span<int> q = rented.AsSpan(0, features.Length);
                lengthData.QuantizeToSpan(features, q);

                return lengthData.FindNearestLabelSimd(q, EnableIndexedNN, LshConfig, rented);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(rented);
            }
        }

        public int[] PredictBatch(double[][] features)
        {
            return PredictBatch(features, useFastFirst: false, parallel: false, maxDegreeOfParallelism: 1);
        }

        public int[] PredictBatch(double[][] features, bool useFastFirst)
        {
            return PredictBatch(features, useFastFirst, parallel: false, maxDegreeOfParallelism: 1);
        }

        public int[] PredictBatch(double[][] features, bool useFastFirst, bool parallel, int maxDegreeOfParallelism)
        {
            if (features == null)
                throw new ArgumentNullException(nameof(features));

            int[] results = new int[features.Length];

            if (!parallel || features.Length == 0)
            {
                int[] buffer = ArrayPool<int>.Shared.Rent(GetMaxFeatureLength(features));
                int[] tmp = ArrayPool<int>.Shared.Rent(GetMaxFeatureLength(features));
                try
                {
                    for (int i = 0; i < features.Length; i++)
                    {
                        results[i] = PredictWithBufferFast(features[i], buffer, tmp, useFastFirst);
                    }
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(buffer);
                    ArrayPool<int>.Shared.Return(tmp);
                }
                return results;
            }

            var options = new ParallelOptions
            {
                MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism)
            };

            Parallel.For(0, features.Length, options,
            () =>
            {
                int[] buffer = ArrayPool<int>.Shared.Rent(GetMaxFeatureLength(features));
                int[] tmp = ArrayPool<int>.Shared.Rent(GetMaxFeatureLength(features));
                return (buffer, tmp);
            },
            (i, state, local) =>
            {
                results[i] = PredictWithBufferFast(features[i], local.buffer, local.tmp, useFastFirst);
                return local;
            },
            local =>
            {
                ArrayPool<int>.Shared.Return(local.buffer);
                ArrayPool<int>.Shared.Return(local.tmp);
            });

            return results;
        }

        private int PredictWithBufferFast(double[] features, int[] buffer, int[] tmp, bool useFastFirst)
        {
            if (features == null) return FallbackLabel;

            if (ExpectedFeatureCount.HasValue && ExpectedFeatureCount.Value != features.Length)
                return FallbackLabel;

            if (!_lengthData.TryGetValue(features.Length, out var lengthData))
                return FallbackLabel;

            Span<int> q = buffer.AsSpan(0, features.Length);
            lengthData.QuantizeToSpan(features, q);

            ulong key = HashKey(q);
            if (useFastFirst && lengthData.Table.TryGetValue(key, out int label))
                return label;

            if (!EnableNearestNeighbor)
                return FallbackLabel;

            return lengthData.FindNearestLabelSimd(q, EnableIndexedNN, LshConfig, tmp);
        }

        private static int GetMaxFeatureLength(double[][] features)
        {
            int max = 0;
            for (int i = 0; i < features.Length; i++)
                if (features[i] != null && features[i].Length > max)
                    max = features[i].Length;
            return Math.Max(1, max);
        }

        public SlidingBatchMetrics EvaluateBatch(
        double[][] features,
        int[] trueLabels,
        bool useFastFirst = false,
        bool parallel = false,
        int maxDegreeOfParallelism = 1)
        {
            if (features == null) throw new ArgumentNullException(nameof(features));
            if (trueLabels == null) throw new ArgumentNullException(nameof(trueLabels));

            if (features.Length != trueLabels.Length)
                throw new ArgumentException("Features and trueLabels arrays must have the same length.");

            int[] predicted = PredictBatch(features, useFastFirst, parallel, maxDegreeOfParallelism);

            return SlidingBatchEvaluator.EvaluatePredictions(predicted, trueLabels);
        }

        public void Save(string path)
        {
            var dto = ModelDtoDouble.FromModel(this);
            var json = JsonSerializer.Serialize(dto, new JsonSerializerOptions
            {
                WriteIndented = true,
                IncludeFields = true
            });
            System.IO.File.WriteAllText(path, json);
        }

        internal static SlidingLookupModelDouble LoadFromJson(string json)
        {
            var dto = JsonSerializer.Deserialize<ModelDtoDouble>(json);
            if (dto == null)
                throw new InvalidOperationException("Failed to load model.");

            var scalingMode = dto.QuantizationScalingMode;
            var clipZ = dto.QuantizationClipZ;
            if (clipZ <= 0) clipZ = 5.0;

            var model = new SlidingLookupModelDouble(
            dto.QuantizationLevels,
            dto.EnableInterpolation,
            dto.EnableNearestNeighbor,
            dto.EnableIndexedNN,
            dto.LshConfig,
            dto.FallbackLabel,
            dto.ExpectedFeatureCount,
            dto.AllowUnseenFeatureCount,
            dto.ClassWeightingMode,
            dto.PredictionMode,
            scalingMode,
            clipZ);


            foreach (var lenEntry in dto.LengthEntries)
            {
                var ld = new LengthDataDouble(lenEntry.Length, dto.QuantizationLevels, dto.ClassWeightingMode, dto.PredictionMode);
                ld.Min = lenEntry.Min.ToArray();
                ld.Max = lenEntry.Max.ToArray();
                ld.BuildQuantizationParameters();

                foreach (var kv in lenEntry.TableEntries)
                    ld.Table[kv.Key] = kv.Value;

                if (lenEntry.LabelCounts != null)
                {
                    foreach (var entry in lenEntry.LabelCounts)
                    {
                        var map = new Dictionary<int, int>();
                        foreach (var p in entry.Pairs)
                            map[p.Label] = p.Count;
                        ld.LabelCounts[entry.Key] = map;
                    }
                }

                if (lenEntry.QuantizedFeatures != null && lenEntry.Labels != null)
                {
                    for (int i = 0; i < lenEntry.QuantizedFeatures.Count; i++)
                    {
                        ld.QuantizedFeatures.Add(lenEntry.QuantizedFeatures[i]);
                        ld.Labels.Add(lenEntry.Labels[i]);
                    }
                }

                ld.RebuildClassWeightsFromLabels();
                ld.RebuildTableFromCounts();

                if (dto.EnableIndexedNN)
                    ld.BuildLshIndex(dto.LshConfig);

                model._lengthData[ld.Length] = ld;
            }

            return model;
        }

        internal IEnumerable<LengthEntryDouble> ExportLengthEntries()
        {
            foreach (var kv in _lengthData)
                yield return LengthEntryDouble.FromLengthData(kv.Value);
        }

        private static ulong HashKey(ReadOnlySpan<int> quantized)
        {
            ulong hash = 14695981039346656037UL;
            for (int i = 0; i < quantized.Length; i++)
            {
                hash ^= (ulong)quantized[i];
                hash *= 1099511628211UL;
            }
            return hash;
        }

        private void AddInterpolationEntriesDouble(
        List<(double[] Features, int Label)> data,
        LengthDataDouble lengthData)
        {
            int limit = Math.Min(1000, data.Count);

            for (int i = 0; i < limit; i++)
            {
                for (int j = i + 1; j < limit; j++)
                {
                    if (data[i].Label != data[j].Label)
                        continue;

                    var a = data[i].Features;
                    var b = data[j].Features;

                    var mid = new double[a.Length];
                    for (int k = 0; k < a.Length; k++)
                        mid[k] = (a[k] + b[k]) * 0.5;

                    lengthData.AddSample(mid, data[i].Label);
                }
            }
        }

        // ================== INTERNAL DATA ==================
        internal sealed partial class LengthDataDouble
        {
            public int Length { get; }
            public int Levels { get; }

            public double[] Min { get; set; }
            public double[] Max { get; set; }

            public double[] Scale { get; private set; }
            public double[] Bias { get; private set; }

            public Dictionary<ulong, int> Table { get; }
            public Dictionary<ulong, Dictionary<int, int>> LabelCounts { get; }
            public List<int[]> QuantizedFeatures { get; }
            public List<int> Labels { get; }
            public Dictionary<int, double> ClassWeights { get; }

            private readonly SlidingClassWeightingMode _weightingMode;
            private readonly SlidingPredictionMode _predictionMode;

            private LshIndex? _lshIndex;

            public LengthDataDouble(int length, int levels, SlidingClassWeightingMode weightingMode, SlidingPredictionMode predictionMode)
            {
                Length = length;
                Levels = levels;

                Min = new double[length];
                Max = new double[length];
                Scale = new double[length];
                Bias = new double[length];

                Table = new Dictionary<ulong, int>();
                LabelCounts = new Dictionary<ulong, Dictionary<int, int>>();
                QuantizedFeatures = new List<int[]>();
                Labels = new List<int>();
                ClassWeights = new Dictionary<int, double>();

                _weightingMode = weightingMode;
                _predictionMode = predictionMode;
            }

            public void BuildQuantizationParameters()
            {
                for (int i = 0; i < Length; i++)
                {
                    double range = Max[i] - Min[i];
                    if (range > 0)
                    {
                        Scale[i] = (Levels - 1) / range;
                        Bias[i] = -Min[i] * Scale[i];
                    }
                    else
                    {
                        Scale[i] = 0;
                        Bias[i] = (Levels - 1) * 0.5;
                    }
                }
            }

            public void AddSample(double[] features, int label)
            {
                var q = Quantize(features);
                ulong key = HashKey(q);

                if (!LabelCounts.TryGetValue(key, out var map))
                {
                    map = new Dictionary<int, int>();
                    LabelCounts[key] = map;
                }

                if (map.TryGetValue(label, out int count))
                    map[label] = count + 1;
                else
                    map[label] = 1;

                QuantizedFeatures.Add(q);
                Labels.Add(label);
            }

            public void FinalizeTraining()
            {
                RebuildClassWeightsFromLabels();
                RebuildTableFromCounts();
            }

            public void RebuildClassWeightsFromLabels()
            {
                ClassWeights.Clear();

                if (Labels.Count == 0)
                    return;

                var counts = new Dictionary<int, int>();
                foreach (var l in Labels)
                {
                    if (counts.TryGetValue(l, out int c))
                        counts[l] = c + 1;
                    else
                        counts[l] = 1;
                }

                int total = Labels.Count;
                int classes = counts.Count;

                foreach (var kv in counts)
                {
                    double weight = 1.0;

                    if (_weightingMode == SlidingClassWeightingMode.InverseFrequency)
                        weight = 1.0 / kv.Value;
                    else if (_weightingMode == SlidingClassWeightingMode.Balanced)
                        weight = (double)total / (classes * kv.Value);

                    ClassWeights[kv.Key] = weight;
                }
            }

            public void RebuildTableFromCounts()
            {
                Table.Clear();

                foreach (var kv in LabelCounts)
                {
                    int bestLabel = int.MaxValue;
                    double bestScore = double.NegativeInfinity;

                    foreach (var lc in kv.Value.OrderBy(p => p.Key))
                    {
                        double weight = 1.0;
                        if (ClassWeights.TryGetValue(lc.Key, out var w))
                            weight = w;

                        double score = lc.Value;
                        if (_weightingMode != SlidingClassWeightingMode.None || _predictionMode == SlidingPredictionMode.MacroBalanced)
                            score = lc.Value * weight;

                        if (score > bestScore || (score == bestScore && lc.Key < bestLabel))
                        {
                            bestScore = score;
                            bestLabel = lc.Key;
                        }
                    }

                    if (bestLabel == int.MaxValue)
                        bestLabel = 0;

                    Table[kv.Key] = bestLabel;
                }
            }

            public int FindNearestLabelSimd(
 ReadOnlySpan<int> query,
 bool useLsh,
 LshConfig config,
 int[] tmpBuffer)
            {
                if (QuantizedFeatures.Count == 0)
                    return 0;

                int nAll = QuantizedFeatures.Count;

                int maxCand = Math.Max(1, config.MaxCandidates);
                if (maxCand > nAll) maxCand = nAll;

                List<int>? candidates = null;
                if (useLsh && _lshIndex != null)
                    candidates = _lshIndex.Query(query, maxCand);

                double bestScore = double.PositiveInfinity;
                int bestLabel = int.MaxValue;

                uint rng = Hash32(query);

                if (candidates != null && candidates.Count > 0)
                {
                    int count = candidates.Count;
                    if (count > maxCand) count = maxCand;

                    for (int i = 0; i < count; i++)
                    {
                        int id = candidates[i];
                        var qv = QuantizedFeatures[id];
                        if (qv == null) continue;

                        int dist = SimdDistance.SumSquared(qv, query);

                        int label = Labels[id];
                        double weight = 1.0;

                        if (_predictionMode == SlidingPredictionMode.MacroBalanced &&
                        ClassWeights.TryGetValue(label, out var w))
                            weight = w;

                        double score = dist / weight;

                        if (score < bestScore || (score == bestScore && label < bestLabel))
                        {
                            bestScore = score;
                            bestLabel = label;
                            if (bestScore == 0) break;
                        }
                    }
                }
                else
                {
                    // SAFE fallback:random subset,NO full scan
                    for (int t = 0; t < maxCand; t++)
                    {
                        int id = NextIndex(ref rng, nAll);
                        var qv = QuantizedFeatures[id];
                        if (qv == null) continue;

                        int dist = SimdDistance.SumSquared(qv, query);

                        int label = Labels[id];
                        double weight = 1.0;

                        if (_predictionMode == SlidingPredictionMode.MacroBalanced &&
                        ClassWeights.TryGetValue(label, out var w))
                            weight = w;

                        double score = dist / weight;

                        if (score < bestScore || (score == bestScore && label < bestLabel))
                        {
                            bestScore = score;
                            bestLabel = label;
                            if (bestScore == 0) break;
                        }
                    }
                }

                if (bestLabel == int.MaxValue)
                    bestLabel = 0;

                return bestLabel;
            }




            public int[] Quantize(double[] features)
            {
                var q = new int[Length];
                QuantizeToSpan(features, q);
                return q;
            }

            public void QuantizeToSpan(double[] features, Span<int> q)
            {
                for (int i = 0; i < Length; i++)
                {
                    double v = features[i];
                    if (double.IsNaN(v)) v = 0;

                    double s = Scale[i];
                    double b = Bias[i];

                    int qi;
                    if (s == 0)
                        qi = (Levels - 1) / 2;
                    else
                        qi = (int)Math.Round(v * s + b);

                    if (qi < 0) qi = 0;
                    if (qi > Levels - 1) qi = Levels - 1;

                    q[i] = qi;
                }
            }

            public void BuildLshIndex(LshConfig config)
            {
                _lshIndex = new LshIndex(Length, config.Bands, config.DimsPerBand, config.Seed);
                _lshIndex.Build(QuantizedFeatures);
            }
        }

        // ====== LOCAL STATE + ACCUMULATOR ======
        private sealed class LocalStateDouble
        {
            public int[] Buffer { get; }
            public WorkerAccumulatorDouble Acc { get; }

            public LocalStateDouble(int[] buffer, WorkerAccumulatorDouble acc)
            {
                Buffer = buffer;
                Acc = acc;
            }
        }

        private sealed class WorkerAccumulatorDouble
        {
            public Dictionary<ulong, Dictionary<int, int>> LabelCounts { get; }

            public int[][]? QuantizedByIndex { get; }
            public int[]? LabelsByIndex { get; }

            private readonly bool _storeSamples;
            private readonly int _total;
            private readonly int _length;

            public WorkerAccumulatorDouble(bool storeSamples, int total, int length)
            {
                _storeSamples = storeSamples;
                _total = total;
                _length = length;

                LabelCounts = new Dictionary<ulong, Dictionary<int, int>>();

                if (_storeSamples)
                {
                    QuantizedByIndex = new int[_total][];
                    LabelsByIndex = new int[_total];
                }
            }

            public void AddCountOnly(ulong key, int label)
            {
                if (!LabelCounts.TryGetValue(key, out var map))
                {
                    map = new Dictionary<int, int>();
                    LabelCounts[key] = map;
                }

                if (map.TryGetValue(label, out int count))
                    map[label] = count + 1;
                else
                    map[label] = 1;
            }

            public void SetSample(int index, ReadOnlySpan<int> q, int label)
            {
                if (!_storeSamples || QuantizedByIndex == null || LabelsByIndex == null)
                    return;

                int[] copy = new int[_length];
                q.CopyTo(copy);
                QuantizedByIndex[index] = copy;
                LabelsByIndex[index] = label;
            }
        }
    }





    // ================== MODEL HEADER DTO ==================
    // Name:ModelHeaderDto
    // Purpose:lightweight header to detect input type
    public sealed class ModelHeaderDto
    {
        public SlidingInputType InputType { get; set; }
    }

    // ================== DTO:FLOAT ==================
    // Name:ModelDtoFloat
    // Purpose:serialization format for float model
    [Obfuscation(Exclude = true, Feature = "all")]
    public sealed class ModelDtoFloat
    {
        public SlidingInputType InputType { get; set; }
        public int QuantizationLevels { get; set; }
        public bool EnableInterpolation { get; set; }
        public bool EnableNearestNeighbor { get; set; }
        public bool EnableIndexedNN { get; set; }
        public LshConfig LshConfig { get; set; }
        public int FallbackLabel { get; set; }
        public int? ExpectedFeatureCount { get; set; }
        public bool AllowUnseenFeatureCount { get; set; }
        public SlidingClassWeightingMode ClassWeightingMode { get; set; }
        public SlidingPredictionMode PredictionMode { get; set; }
        public SlidingQuantizationScalingMode QuantizationScalingMode { get; set; } = SlidingQuantizationScalingMode.MinMax;
        public double QuantizationClipZ { get; set; } = 5.0;
        public List<LengthEntryFloat> LengthEntries { get; set; } = new();

        public static ModelDtoFloat FromModel(SlidingLookupModelFloat model)
        {
            var dto = new ModelDtoFloat
            {
                InputType = SlidingInputType.Float,
                QuantizationLevels = model.QuantizationLevels,
                EnableInterpolation = model.EnableInterpolation,
                EnableNearestNeighbor = model.EnableNearestNeighbor,
                EnableIndexedNN = model.EnableIndexedNN,
                LshConfig = model.LshConfig,
                FallbackLabel = model.FallbackLabel,
                ExpectedFeatureCount = model.ExpectedFeatureCount,
                AllowUnseenFeatureCount = model.AllowUnseenFeatureCount,
                ClassWeightingMode = model.ClassWeightingMode,
                PredictionMode = model.PredictionMode,
                QuantizationScalingMode = model.QuantizationScalingMode,
                QuantizationClipZ = model.QuantizationClipZ,
            };

            foreach (var lengthEntry in model.ExportLengthEntries())
                dto.LengthEntries.Add(lengthEntry);

            return dto;
        }
    }

    [Obfuscation(Exclude = true, Feature = "all")]
    public sealed class ModelDtoDouble
    {
        public SlidingInputType InputType { get; set; }
        public int QuantizationLevels { get; set; }
        public bool EnableInterpolation { get; set; }
        public bool EnableNearestNeighbor { get; set; }
        public bool EnableIndexedNN { get; set; }
        public LshConfig LshConfig { get; set; }
        public int FallbackLabel { get; set; }
        public int? ExpectedFeatureCount { get; set; }
        public bool AllowUnseenFeatureCount { get; set; }
        public SlidingClassWeightingMode ClassWeightingMode { get; set; }
        public SlidingPredictionMode PredictionMode { get; set; }
        public SlidingQuantizationScalingMode QuantizationScalingMode { get; set; } = SlidingQuantizationScalingMode.MinMax;
        public double QuantizationClipZ { get; set; } = 5.0;
        public List<LengthEntryDouble> LengthEntries { get; set; } = new();

        public static ModelDtoDouble FromModel(SlidingLookupModelDouble model)
        {
            var dto = new ModelDtoDouble
            {
                InputType = SlidingInputType.Double,
                QuantizationLevels = model.QuantizationLevels,
                EnableInterpolation = model.EnableInterpolation,
                EnableNearestNeighbor = model.EnableNearestNeighbor,
                EnableIndexedNN = model.EnableIndexedNN,
                LshConfig = model.LshConfig,
                FallbackLabel = model.FallbackLabel,
                ExpectedFeatureCount = model.ExpectedFeatureCount,
                AllowUnseenFeatureCount = model.AllowUnseenFeatureCount,
                ClassWeightingMode = model.ClassWeightingMode,
                PredictionMode = model.PredictionMode,

                QuantizationScalingMode = model.QuantizationScalingMode,
                QuantizationClipZ = model.QuantizationClipZ,
            };

            foreach (var lengthEntry in model.ExportLengthEntries())
                dto.LengthEntries.Add(lengthEntry);

            return dto;
        }
    }
    [Obfuscation(Exclude = true, Feature = "all")]
    public sealed class LengthEntryFloat
    {
        public int Length { get; set; }
        public List<float> Min { get; set; } = new();
        public List<float> Max { get; set; } = new();

        public List<KeyValueUlongInt> TableEntries { get; set; } = new();
        public List<LabelCountEntry> LabelCounts { get; set; } = new();

        public List<int[]>? QuantizedFeatures { get; set; }
        public List<int>? Labels { get; set; }

        internal static LengthEntryFloat FromLengthData(SlidingLookupModelFloat.LengthDataFloat data)
        {
            var entry = new LengthEntryFloat
            {
                Length = data.Length,
                Min = data.Min.ToList(),
                Max = data.Max.ToList(),
                TableEntries = data.Table.Select(kv => new KeyValueUlongInt(kv.Key, kv.Value)).ToList(),
                QuantizedFeatures = data.QuantizedFeatures.ToList(),
                Labels = data.Labels.ToList()
            };

            foreach (var kv in data.LabelCounts)
            {
                var e = new LabelCountEntry { Key = kv.Key };
                foreach (var p in kv.Value)
                    e.Pairs.Add(new LabelCountPair { Label = p.Key, Count = p.Value });
                entry.LabelCounts.Add(e);
            }

            return entry;
        }
    }
    [Obfuscation(Exclude = true, Feature = "all")]
    public sealed class LengthEntryDouble
    {
        public int Length { get; set; }
        public List<double> Min { get; set; } = new();
        public List<double> Max { get; set; } = new();

        public List<KeyValueUlongInt> TableEntries { get; set; } = new();
        public List<LabelCountEntry> LabelCounts { get; set; } = new();

        public List<int[]>? QuantizedFeatures { get; set; }
        public List<int>? Labels { get; set; }

        internal static LengthEntryDouble FromLengthData(SlidingLookupModelDouble.LengthDataDouble data)
        {
            var entry = new LengthEntryDouble
            {
                Length = data.Length,
                Min = data.Min.ToList(),
                Max = data.Max.ToList(),
                TableEntries = data.Table.Select(kv => new KeyValueUlongInt(kv.Key, kv.Value)).ToList(),
                QuantizedFeatures = data.QuantizedFeatures.ToList(),
                Labels = data.Labels.ToList()
            };

            foreach (var kv in data.LabelCounts)
            {
                var e = new LabelCountEntry { Key = kv.Key };
                foreach (var p in kv.Value)
                    e.Pairs.Add(new LabelCountPair { Label = p.Key, Count = p.Value });
                entry.LabelCounts.Add(e);
            }

            return entry;
        }
    }
    [Obfuscation(Exclude = true, Feature = "all")]
    public sealed class LabelCountEntry
    {
        public ulong Key { get; set; }
        public List<LabelCountPair> Pairs { get; set; } = new();
    }
    [Obfuscation(Exclude = true, Feature = "all")]
    public sealed class LabelCountPair
    {
        public int Label { get; set; }
        public int Count { get; set; }
    }

    public readonly struct KeyValueUlongInt
    {
        public ulong Key { get; }
        public int Value { get; }

        public KeyValueUlongInt(ulong key, int value)
        {
            Key = key;
            Value = value;
        }
    }

    public static class SlidingModelExtensions
    {
        // ---------- TRAIN PARALLEL (FLOAT) ----------
        public static void TrainParallel(
        this ISlidingClassifierModel model,
        IEnumerable<(float[] Features, int Label)> data)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (data == null) throw new ArgumentNullException(nameof(data));

            if (model is ISlidingClassifierModel<float> typed)
            {
                typed.TrainParallel(data);
                return;
            }

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but float[] data was provided.");
        }

        public static void TrainParallel(
        this ISlidingClassifierModel model,
        IEnumerable<(float[] Features, int Label)> data,
        int maxDegreeOfParallelism)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (data == null) throw new ArgumentNullException(nameof(data));

            if (model is ISlidingClassifierModel<float> typed)
            {
                typed.TrainParallel(data, maxDegreeOfParallelism);
                return;
            }

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but float[] data was provided.");
        }

        // ---------- TRAIN PARALLEL (DOUBLE) ----------
        public static void TrainParallel(
        this ISlidingClassifierModel model,
        IEnumerable<(double[] Features, int Label)> data)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (data == null) throw new ArgumentNullException(nameof(data));

            if (model is ISlidingClassifierModel<double> typed)
            {
                typed.TrainParallel(data);
                return;
            }

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but double[] data was provided.");
        }

        public static void TrainParallel(
        this ISlidingClassifierModel model,
        IEnumerable<(double[] Features, int Label)> data,
        int maxDegreeOfParallelism)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (data == null) throw new ArgumentNullException(nameof(data));

            if (model is ISlidingClassifierModel<double> typed)
            {
                typed.TrainParallel(data, maxDegreeOfParallelism);
                return;
            }

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but double[] data was provided.");
        }

        // ---------- TRAIN (FLOAT) ----------
        public static void Train(
        this ISlidingClassifierModel model,
        IEnumerable<(float[] Features, int Label)> data)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (data == null) throw new ArgumentNullException(nameof(data));

            if (model is ISlidingClassifierModel<float> typed)
            {
                typed.Train(data);
                return;
            }

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but float[] data was provided.");
        }

        // ---------- TRAIN (DOUBLE) ----------
        public static void Train(
        this ISlidingClassifierModel model,
        IEnumerable<(double[] Features, int Label)> data)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (data == null) throw new ArgumentNullException(nameof(data));

            if (model is ISlidingClassifierModel<double> typed)
            {
                typed.Train(data);
                return;
            }

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but double[] data was provided.");
        }

        // ========== PREDICT BATCH (FLOAT) ==========
        public static int[] PredictBatch(
        this ISlidingClassifierModel model,
        float[][] features)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));

            if (model is ISlidingClassifierModel<float> typed)
                return typed.PredictBatch(features);

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but float[][] features were provided.");
        }

        public static int[] PredictBatch(
        this ISlidingClassifierModel model,
        float[][] features,
        bool useFastFirst)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));

            if (model is ISlidingClassifierModel<float> typed)
                return typed.PredictBatch(features, useFastFirst);

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but float[][] features were provided.");
        }

        public static int[] PredictBatch(
        this ISlidingClassifierModel model,
        float[][] features,
        bool useFastFirst,
        bool parallel,
        int maxDegreeOfParallelism)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));

            if (model is ISlidingClassifierModel<float> typed)
                return typed.PredictBatch(features, useFastFirst, parallel, maxDegreeOfParallelism);

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but float[][] features were provided.");
        }

        // ========== PREDICT BATCH (DOUBLE) ==========
        public static int[] PredictBatch(
        this ISlidingClassifierModel model,
        double[][] features)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));

            if (model is ISlidingClassifierModel<double> typed)
                return typed.PredictBatch(features);

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but double[][] features were provided.");
        }

        public static int[] PredictBatch(
        this ISlidingClassifierModel model,
        double[][] features,
        bool useFastFirst)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));

            if (model is ISlidingClassifierModel<double> typed)
                return typed.PredictBatch(features, useFastFirst);

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but double[][] features were provided.");
        }

        public static int[] PredictBatch(
        this ISlidingClassifierModel model,
        double[][] features,
        bool useFastFirst,
        bool parallel,
        int maxDegreeOfParallelism)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));

            if (model is ISlidingClassifierModel<double> typed)
                return typed.PredictBatch(features, useFastFirst, parallel, maxDegreeOfParallelism);

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but double[][] features were provided.");
        }

        // ---------- PREDICT (FLOAT) ----------
        public static int Predict(
        this ISlidingClassifierModel model,
        float[] features)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));

            if (model is ISlidingClassifierModel<float> typed)
                return typed.Predict(features);

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but float[] features were provided.");
        }

        // ---------- PREDICT (DOUBLE) ----------
        public static int Predict(
        this ISlidingClassifierModel model,
        double[] features)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));

            if (model is ISlidingClassifierModel<double> typed)
                return typed.Predict(features);

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but double[] features were provided.");
        }

        // ---------- TRY PREDICT FAST (FLOAT) ----------
        public static bool TryPredictFast(
        this ISlidingClassifierModel model,
        float[] features,
        out int label)
        {
            label = 0;

            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));

            if (model is ISlidingClassifierModel<float> typed)
                return typed.TryPredictFast(features, out label);

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but float[] features were provided.");
        }

        // ---------- TRY PREDICT FAST (DOUBLE) ----------
        public static bool TryPredictFast(
        this ISlidingClassifierModel model,
        double[] features,
        out int label)
        {
            label = 0;

            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));

            if (model is ISlidingClassifierModel<double> typed)
                return typed.TryPredictFast(features, out label);

            throw new InvalidOperationException(
            $"Model input type is {model.InputType},but double[] features were provided.");
        }

        // ---------- EVALUATE BATCH (FLOAT) ----------
        public static SlidingBatchMetrics EvaluateBatch(
        this ISlidingClassifierModel model,
        float[][] features,
        int[] trueLabels,
        bool useFastFirst = false,
        bool parallel = false,
        int maxDegreeOfParallelism = 1)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));
            if (trueLabels == null) throw new ArgumentNullException(nameof(trueLabels));

            if (model is not ISlidingClassifierModel<float> typed)
                throw new InvalidOperationException(
                $"Model input type is {model.InputType},but float[][] features were provided.");

            int[] predicted = typed.PredictBatch(features, useFastFirst, parallel, maxDegreeOfParallelism);

            return SlidingBatchEvaluator.EvaluatePredictions(predicted, trueLabels);
        }

        // ---------- EVALUATE BATCH (DOUBLE) ----------
        public static SlidingBatchMetrics EvaluateBatch(
        this ISlidingClassifierModel model,
        double[][] features,
        int[] trueLabels,
        bool useFastFirst = false,
        bool parallel = false,
        int maxDegreeOfParallelism = 1)
        {
            if (model == null) throw new ArgumentNullException(nameof(model));
            if (features == null) throw new ArgumentNullException(nameof(features));
            if (trueLabels == null) throw new ArgumentNullException(nameof(trueLabels));

            if (model is not ISlidingClassifierModel<double> typed)
                throw new InvalidOperationException(
                $"Model input type is {model.InputType},but double[][] features were provided.");

            int[] predicted = typed.PredictBatch(features, useFastFirst, parallel, maxDegreeOfParallelism);

            return SlidingBatchEvaluator.EvaluatePredictions(predicted, trueLabels);
        }
    }

}
