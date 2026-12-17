using System;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace SlidingRank.FastCalc
{
    public enum FastCalcRangeFitMode
    {
        MinMax,
        MeanStdClip
    }

    public readonly record struct FastCalcTrainedRanges(
    (double Min, double Max) F,
    (double Min, double Max) R,
    (double Min, double Max) T,
    (double Min, double Max) Er);

    public static class FastCalcQuantizerTraining
    {
        /// <summary>
        /// Обучить диапазоны по массивам. Подходит для batch/ETL.
        /// Можно ограничить число примеров через maxSamples (0 = все).
        /// </summary>
        public static FastCalcTrainedRanges TrainRangesFromArrays(
 ReadOnlySpan<double> f,
 ReadOnlySpan<double> r,
 ReadOnlySpan<double> t,
 ReadOnlySpan<double> er,
 FastCalcRangeFitMode mode = FastCalcRangeFitMode.MeanStdClip,
 double clipZ = 5.0,
 int maxSamples = 0,
 int sampleStride = 1,
 bool parallel = true,
 int maxDegreeOfParallelism = 0)
        {
            int n = f.Length;
            if (r.Length != n || t.Length != n || er.Length != n)
                throw new ArgumentException("Input arrays must have the same length.");
            if (n == 0) throw new ArgumentException("Empty training data.");
            if (sampleStride <= 0) throw new ArgumentOutOfRangeException(nameof(sampleStride));
            if (clipZ <= 0) clipZ = 5.0;

            int take = maxSamples > 0 ? Math.Min(n, maxSamples) : n;

            int eff = 0;
            for (int i = 0; i < take; i += sampleStride) eff++;
            if (eff <= 0) throw new ArgumentException("No samples after stride/maxSamples.");

            int dop = maxDegreeOfParallelism <= 0 ? Environment.ProcessorCount : Math.Max(1, maxDegreeOfParallelism);

            // Span нельзя использовать внутри Parallel.For лямбд => параллельный режим только через Memory overload.
            if (parallel && dop > 1 && eff >= 200_000)
            {
                // Если у вас исходно массивы,вызывайте сразу TrainRangesFromMemory(fArray,...) чтобы не было копий.
                // Тут безопасный fallback:копируем (тренировка выполняется редко).
                return TrainRangesFromMemory(
                f.ToArray(),
                r.ToArray(),
                t.ToArray(),
                er.ToArray(),
                mode, clipZ, maxSamples, sampleStride, parallel: true, maxDegreeOfParallelism: dop);
            }

            // single-thread path (без лямбд,Span ок)
            var acc = new Acc();
            for (int i = 0; i < take; i += sampleStride)
                acc.Add(f[i], r[i], t[i], er[i]);

            return BuildRanges(acc, mode, clipZ);
        }
        public static FastCalcTrainedRanges TrainRangesFromMemory(
 ReadOnlyMemory<double> f,
 ReadOnlyMemory<double> r,
 ReadOnlyMemory<double> t,
 ReadOnlyMemory<double> er,
 FastCalcRangeFitMode mode = FastCalcRangeFitMode.MeanStdClip,
 double clipZ = 5.0,
 int maxSamples = 0,
 int sampleStride = 1,
 bool parallel = true,
 int maxDegreeOfParallelism = 0)
        {
            int n = f.Length;
            if (r.Length != n || t.Length != n || er.Length != n)
                throw new ArgumentException("Input arrays must have the same length.");
            if (n == 0) throw new ArgumentException("Empty training data.");
            if (sampleStride <= 0) throw new ArgumentOutOfRangeException(nameof(sampleStride));
            if (clipZ <= 0) clipZ = 5.0;

            int take = maxSamples > 0 ? Math.Min(n, maxSamples) : n;

            int eff = 0;
            for (int i = 0; i < take; i += sampleStride) eff++;
            if (eff <= 0) throw new ArgumentException("No samples after stride/maxSamples.");

            int dop = maxDegreeOfParallelism <= 0 ? Environment.ProcessorCount : Math.Max(1, maxDegreeOfParallelism);

            if (!parallel || dop == 1 || eff < 200_000)
            {
                var fs = f.Span;
                var rs = r.Span;
                var ts = t.Span;
                var es = er.Span;

                var acc = new Acc();
                for (int i = 0; i < take; i += sampleStride)
                    acc.Add(fs[i], rs[i], ts[i], es[i]);

                return BuildRanges(acc, mode, clipZ);
            }

            int chunk = Math.Max(50_000, eff / (dop * 4));
            var opts = new ParallelOptions { MaxDegreeOfParallelism = dop };

            object gate = new object();
            var global = new Acc();

            Parallel.For(0, take, opts,
            () => new Acc(),
            (start, _, local) =>
            {
                // Внутри лямбды получаем Span из Memory — это разрешено
                var fs = f.Span;
                var rs = r.Span;
                var ts = t.Span;
                var es = er.Span;

                int end = Math.Min(take, start + chunk * sampleStride);
                for (int i = start; i < end; i += sampleStride)
                    local.Add(fs[i], rs[i], ts[i], es[i]);

                return local;
            },
            local =>
            {
                lock (gate) global.Merge(local);
            });

            return BuildRanges(global, mode, clipZ);
        }



        /// <summary>
        /// Обучить диапазоны по IEnumerable (стрим/поток). Можно ограничить maxSamples.
        /// </summary>
        public static FastCalcTrainedRanges TrainRangesFromSequence(
        IEnumerable<Vars4> samples,
        FastCalcRangeFitMode mode = FastCalcRangeFitMode.MeanStdClip,
        double clipZ = 5.0,
        int maxSamples = 1_000_000)
        {
            if (samples == null) throw new ArgumentNullException(nameof(samples));
            if (clipZ <= 0) clipZ = 5.0;

            var acc = new Acc();
            int n = 0;

            foreach (var s in samples)
            {
                acc.Add(s.F, s.R, s.T, s.Er);
                n++;
                if (maxSamples > 0 && n >= maxSamples) break;
            }

            if (n == 0) throw new ArgumentException("No samples.");

            return BuildRanges(acc, mode, clipZ);
        }

        /// <summary>
        /// Создать новый FastCalcOptions на основе baseOptions,но с обученными RangeF/RangeR/RangeT/RangeEr.
        /// Удобно для "options without ranges" -> train -> compile.
        /// </summary>
        public static FastCalcOptions WithTrainedRanges(
        FastCalcOptions baseOptions,
        FastCalcTrainedRanges ranges,
        bool enableCache = true)
        {
            if (baseOptions == null) throw new ArgumentNullException(nameof(baseOptions));

            // Создаём новый объект (init-only)
            return new FastCalcOptions
            {
                UseFastMathTables = baseOptions.UseFastMathTables,
                TrigTableSize = baseOptions.TrigTableSize,
                ExpMin = baseOptions.ExpMin,
                ExpMax = baseOptions.ExpMax,
                ExpTableSize = baseOptions.ExpTableSize,
                LogMin = baseOptions.LogMin,
                LogMax = baseOptions.LogMax,
                LogTableSize = baseOptions.LogTableSize,

                EnableCache = enableCache,
                QuantBitsPerVar = baseOptions.QuantBitsPerVar,
                CacheMaxBytes = baseOptions.CacheMaxBytes,
                CacheThreadSafe = baseOptions.CacheThreadSafe,

                RangeF = ranges.F,
                RangeR = ranges.R,
                RangeT = ranges.T,
                RangeEr = ranges.Er
            };
        }

        /// <summary>
        /// Прогрев кэша:просто выполняем Eval по выборке (если кэш включён,он заполнится).
        /// sampleStride позволяет прогреть "равномерно" по данным.
        /// </summary>
        public static void WarmupCache(
        FastCalc4 calc,
        ReadOnlySpan<double> f,
        ReadOnlySpan<double> r,
        ReadOnlySpan<double> t,
        ReadOnlySpan<double> er,
        int maxItems = 1_000_000,
        int sampleStride = 1)
        {
            if (calc == null) throw new ArgumentNullException(nameof(calc));
            int n = f.Length;
            if (r.Length != n || t.Length != n || er.Length != n)
                throw new ArgumentException("Input arrays must have the same length.");
            if (sampleStride <= 0) throw new ArgumentOutOfRangeException(nameof(sampleStride));

            int take = maxItems > 0 ? Math.Min(n, maxItems) : n;

            for (int i = 0; i < take; i += sampleStride)
                _ = calc.Eval(f[i], r[i], t[i], er[i]);
        }

        // =========================
        // internal accumulator
        // =========================

        private sealed class Acc
        {
            public long N;

            public double SumF, SumR, SumT, SumE;
            public double SumSqF, SumSqR, SumSqT, SumSqE;

            public double MinF = double.PositiveInfinity;
            public double MinR = double.PositiveInfinity;
            public double MinT = double.PositiveInfinity;
            public double MinE = double.PositiveInfinity;

            public double MaxF = double.NegativeInfinity;
            public double MaxR = double.NegativeInfinity;
            public double MaxT = double.NegativeInfinity;
            public double MaxE = double.NegativeInfinity;

            public void Add(double f, double r, double t, double e)
            {
                // sanitize NaN/Inf to 0 (matching your ML code style)
                if (!double.IsFinite(f)) f = 0;
                if (!double.IsFinite(r)) r = 0;
                if (!double.IsFinite(t)) t = 0;
                if (!double.IsFinite(e)) e = 0;

                N++;

                SumF += f; SumR += r; SumT += t; SumE += e;
                SumSqF += f * f; SumSqR += r * r; SumSqT += t * t; SumSqE += e * e;

                if (f < MinF) MinF = f;
                if (r < MinR) MinR = r;
                if (t < MinT) MinT = t;
                if (e < MinE) MinE = e;

                if (f > MaxF) MaxF = f;
                if (r > MaxR) MaxR = r;
                if (t > MaxT) MaxT = t;
                if (e > MaxE) MaxE = e;
            }

            public void Merge(Acc o)
            {
                if (o.N == 0) return;

                N += o.N;

                SumF += o.SumF; SumR += o.SumR; SumT += o.SumT; SumE += o.SumE;
                SumSqF += o.SumSqF; SumSqR += o.SumSqR; SumSqT += o.SumSqT; SumSqE += o.SumSqE;

                if (o.MinF < MinF) MinF = o.MinF;
                if (o.MinR < MinR) MinR = o.MinR;
                if (o.MinT < MinT) MinT = o.MinT;
                if (o.MinE < MinE) MinE = o.MinE;

                if (o.MaxF > MaxF) MaxF = o.MaxF;
                if (o.MaxR > MaxR) MaxR = o.MaxR;
                if (o.MaxT > MaxT) MaxT = o.MaxT;
                if (o.MaxE > MaxE) MaxE = o.MaxE;
            }
        }

        private static FastCalcTrainedRanges BuildRanges(Acc a, FastCalcRangeFitMode mode, double clipZ)
        {
            if (a.N <= 0) throw new InvalidOperationException("No samples.");

            if (mode == FastCalcRangeFitMode.MinMax)
            {
                return new FastCalcTrainedRanges(
                FixRange(a.MinF, a.MaxF),
                FixRange(a.MinR, a.MaxR),
                FixRange(a.MinT, a.MaxT),
                FixRange(a.MinE, a.MaxE));
            }

            // MeanStdClip (clipped inside observed min/max)
            return new FastCalcTrainedRanges(
            Clip(a.MinF, a.MaxF, a.SumF, a.SumSqF, a.N, clipZ),
            Clip(a.MinR, a.MaxR, a.SumR, a.SumSqR, a.N, clipZ),
            Clip(a.MinT, a.MaxT, a.SumT, a.SumSqT, a.N, clipZ),
            Clip(a.MinE, a.MaxE, a.SumE, a.SumSqE, a.N, clipZ));
        }

        private static (double Min, double Max) FixRange(double min, double max)
        {
            if (!double.IsFinite(min) || !double.IsFinite(max) || !(min < max))
            {
                // fallback to a safe small range
                return (-1.0, 1.0);
            }
            return (min, max);
        }

        private static (double Min, double Max) Clip(double min, double max, double sum, double sumsq, long n, double z)
        {
            if (!double.IsFinite(min) || !double.IsFinite(max) || !(min < max))
                return (-1.0, 1.0);

            double mean = sum / n;
            double var = (sumsq / n) - mean * mean;
            if (var < 0) var = 0;
            double std = Math.Sqrt(var);

            double lo = mean - z * std;
            double hi = mean + z * std;

            if (lo < min) lo = min;
            if (hi > max) hi = max;

            if (!(lo < hi))
            {
                lo = min;
                hi = max;
            }

            return (lo, hi);
        }
    }
}
