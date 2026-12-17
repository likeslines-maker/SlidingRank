using System;
using System.Threading.Tasks;

namespace SlidingRank.FastCalc
{
    public static class FastCalcNQuantizerTraining
    {
        /// <summary>
        /// Train ranges from flat matrix varsFlat[rows*varCount].
        /// Returns ranges[varCount].
        /// </summary>
        public static (double Min, double Max)[] TrainRangesFromFlat(
 ReadOnlyMemory<double> varsFlat,
 int rows,
 int varCount,
 FastCalcRangeFitMode mode = FastCalcRangeFitMode.MeanStdClip,
 double clipZ = 5.0,
 int maxSamples = 0,
 int sampleStride = 1,
 bool parallel = true,
 int maxDegreeOfParallelism = 0)
        {
            if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
            if (varCount <= 0) throw new ArgumentOutOfRangeException(nameof(varCount));
            if (varsFlat.Length < rows * varCount) throw new ArgumentException("varsFlat too small");
            if (sampleStride <= 0) throw new ArgumentOutOfRangeException(nameof(sampleStride));
            if (clipZ <= 0) clipZ = 5.0;

            int takeRows = maxSamples > 0 ? Math.Min(rows, maxSamples) : rows;
            int dop = maxDegreeOfParallelism <= 0 ? Environment.ProcessorCount : Math.Max(1, maxDegreeOfParallelism);

            var span = varsFlat.Span;

            if (!parallel || dop == 1 || takeRows < 200_000)
            {
                var acc = new Acc(varCount);
                for (int r = 0; r < takeRows; r += sampleStride)
                    acc.AddRow(span, r * varCount);

                return acc.Build(mode, clipZ);
            }

            int chunk = Math.Max(50_000, takeRows / (dop * 4));
            var opts = new ParallelOptions { MaxDegreeOfParallelism = dop };

            object gate = new object();
            var global = new Acc(varCount);

            Parallel.For(0, takeRows, opts,
            () => new Acc(varCount),
            (start, _, local) =>
            {
                // внутри лямбды берём Span из Memory (это разрешено)
                var s = varsFlat.Span;

                int end = Math.Min(takeRows, start + chunk);
                for (int r = start; r < end; r += sampleStride)
                    local.AddRow(s, r * varCount);

                return local;
            },
            local =>
            {
                lock (gate) global.Merge(local);
            });

            return global.Build(mode, clipZ);
        }

        public static (double Min, double Max)[] TrainRangesFromFlat(
 ReadOnlySpan<double> varsFlat,
 int rows,
 int varCount,
 FastCalcRangeFitMode mode = FastCalcRangeFitMode.MeanStdClip,
 double clipZ = 5.0,
 int maxSamples = 0,
 int sampleStride = 1)
        {
            if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
            if (varCount <= 0) throw new ArgumentOutOfRangeException(nameof(varCount));
            if (varsFlat.Length < rows * varCount) throw new ArgumentException("varsFlat too small");
            if (sampleStride <= 0) throw new ArgumentOutOfRangeException(nameof(sampleStride));
            if (clipZ <= 0) clipZ = 5.0;

            int takeRows = maxSamples > 0 ? Math.Min(rows, maxSamples) : rows;

            var acc = new Acc(varCount);
            for (int r = 0; r < takeRows; r += sampleStride)
                acc.AddRow(varsFlat, r * varCount);

            return acc.Build(mode, clipZ);
        }

        private sealed class Acc
        {
            private readonly int _k;
            public long N;

            public readonly double[] Sum;
            public readonly double[] SumSq;
            public readonly double[] Min;
            public readonly double[] Max;

            public Acc(int k)
            {
                _k = k;
                Sum = new double[k];
                SumSq = new double[k];
                Min = new double[k];
                Max = new double[k];

                for (int i = 0; i < k; i++)
                {
                    Min[i] = double.PositiveInfinity;
                    Max[i] = double.NegativeInfinity;
                }
            }

            public void AddRow(ReadOnlySpan<double> flat, int baseIdx)
            {
                N++;
                for (int i = 0; i < _k; i++)
                {
                    double v = flat[baseIdx + i];
                    if (!double.IsFinite(v)) v = 0;

                    Sum[i] += v;
                    SumSq[i] += v * v;

                    if (v < Min[i]) Min[i] = v;
                    if (v > Max[i]) Max[i] = v;
                }
            }

            public void Merge(Acc o)
            {
                if (o.N == 0) return;
                N += o.N;
                for (int i = 0; i < _k; i++)
                {
                    Sum[i] += o.Sum[i];
                    SumSq[i] += o.SumSq[i];
                    if (o.Min[i] < Min[i]) Min[i] = o.Min[i];
                    if (o.Max[i] > Max[i]) Max[i] = o.Max[i];
                }
            }

            public (double Min, double Max)[] Build(FastCalcRangeFitMode mode, double clipZ)
            {
                if (N <= 0) throw new InvalidOperationException("No samples.");

                var ranges = new (double Min, double Max)[_k];

                for (int i = 0; i < _k; i++)
                {
                    double lo = Min[i], hi = Max[i];
                    if (!double.IsFinite(lo) || !double.IsFinite(hi) || !(lo < hi))
                    {
                        ranges[i] = (-1.0, 1.0);
                        continue;
                    }

                    if (mode == FastCalcRangeFitMode.MinMax)
                    {
                        ranges[i] = (lo, hi);
                        continue;
                    }

                    // MeanStdClip
                    double mean = Sum[i] / N;
                    double var = (SumSq[i] / N) - mean * mean;
                    if (var < 0) var = 0;
                    double std = Math.Sqrt(var);

                    double cLo = mean - clipZ * std;
                    double cHi = mean + clipZ * std;

                    if (cLo < lo) cLo = lo;
                    if (cHi > hi) cHi = hi;

                    if (!(cLo < cHi)) { cLo = lo; cHi = hi; }

                    ranges[i] = (cLo, cHi);
                }

                return ranges;
            }
        }
    }
}
