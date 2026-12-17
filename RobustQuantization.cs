using System;
using System.Buffers;
using System.Threading.Tasks;

namespace SlidingRank.ML
{
    internal static class RobustQuantization
    {
        internal static void ApplyMeanStdClipFloat(
        (float[] Features, int Label)[] samples,
        SlidingLookupModelFloat.LengthDataFloat lengthData,
        double clipZ,
        int maxDegreeOfParallelism)
        {
            int len = lengthData.Length;
            if (samples.Length == 0 || len <= 0) return;

            // original min/max already computed by BuildMinMaxParallelFloat
            var origMin = lengthData.Min;
            var origMax = lengthData.Max;

            // compute mean/std with parallel sums
            int n = samples.Length;

            var options = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism) };

            // global accumulators
            double[] sum = new double[len];
            double[] sumsq = new double[len];
            object gate = new object();

            Parallel.For(0, n, options,
            () =>
            {
                var lsum = ArrayPool<double>.Shared.Rent(len);
                var lsq = ArrayPool<double>.Shared.Rent(len);
                Array.Clear(lsum);
                Array.Clear(lsq);
                return (lsum, lsq);
            },
            (i, _, local) =>
            {
                var x = samples[i].Features;
                if (x == null) return local;

                for (int j = 0; j < len; j++)
                {
                    double v = x[j];
                    if (double.IsNaN(v) || double.IsInfinity(v)) v = 0;
                    local.lsum[j] += v;
                    local.lsq[j] += v * v;
                }
                return local;
            },
            local =>
            {
                lock (gate)
                {
                    for (int j = 0; j < len; j++)
                    {
                        sum[j] += local.lsum[j];
                        sumsq[j] += local.lsq[j];
                    }
                }
                ArrayPool<double>.Shared.Return(local.lsum);
                ArrayPool<double>.Shared.Return(local.lsq);
            });

            // set clipped min/max
            var minNew = new float[len];
            var maxNew = new float[len];

            double z = clipZ <= 0 ? 0 : clipZ;
            const double eps = 1e-18;

            for (int j = 0; j < len; j++)
            {
                double mean = sum[j] / n;
                double var = (sumsq[j] / n) - mean * mean;
                if (var < eps) var = 0;

                double std = Math.Sqrt(var);

                double lo = mean - z * std;
                double hi = mean + z * std;

                // clip inside observed min/max to avoid expanding beyond data
                double omin = origMin[j];
                double omax = origMax[j];

                if (lo < omin) lo = omin;
                if (hi > omax) hi = omax;

                // fallback if degenerate
                if (!(lo <= hi))
                {
                    lo = omin;
                    hi = omax;
                }

                // final safety
                if (double.IsNaN(lo) || double.IsInfinity(lo)) lo = 0;
                if (double.IsNaN(hi) || double.IsInfinity(hi)) hi = 0;

                minNew[j] = (float)lo;
                maxNew[j] = (float)hi;
            }

            lengthData.Min = minNew;
            lengthData.Max = maxNew;
        }

        internal static void ApplyMeanStdClipDouble(
        (double[] Features, int Label)[] samples,
        SlidingLookupModelDouble.LengthDataDouble lengthData,
        double clipZ,
        int maxDegreeOfParallelism)
        {
            int len = lengthData.Length;
            if (samples.Length == 0 || len <= 0) return;

            var origMin = lengthData.Min;
            var origMax = lengthData.Max;

            int n = samples.Length;

            var options = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism) };

            double[] sum = new double[len];
            double[] sumsq = new double[len];
            object gate = new object();

            Parallel.For(0, n, options,
            () =>
            {
                var lsum = ArrayPool<double>.Shared.Rent(len);
                var lsq = ArrayPool<double>.Shared.Rent(len);
                Array.Clear(lsum);
                Array.Clear(lsq);
                return (lsum, lsq);
            },
            (i, _, local) =>
            {
                var x = samples[i].Features;
                if (x == null) return local;

                for (int j = 0; j < len; j++)
                {
                    double v = x[j];
                    if (double.IsNaN(v) || double.IsInfinity(v)) v = 0;
                    local.lsum[j] += v;
                    local.lsq[j] += v * v;
                }
                return local;
            },
            local =>
            {
                lock (gate)
                {
                    for (int j = 0; j < len; j++)
                    {
                        sum[j] += local.lsum[j];
                        sumsq[j] += local.lsq[j];
                    }
                }
                ArrayPool<double>.Shared.Return(local.lsum);
                ArrayPool<double>.Shared.Return(local.lsq);
            });

            var minNew = new double[len];
            var maxNew = new double[len];

            double z = clipZ <= 0 ? 0 : clipZ;
            const double eps = 1e-18;

            for (int j = 0; j < len; j++)
            {
                double mean = sum[j] / n;
                double var = (sumsq[j] / n) - mean * mean;
                if (var < eps) var = 0;

                double std = Math.Sqrt(var);

                double lo = mean - z * std;
                double hi = mean + z * std;

                double omin = origMin[j];
                double omax = origMax[j];

                if (lo < omin) lo = omin;
                if (hi > omax) hi = omax;

                if (!(lo <= hi))
                {
                    lo = omin;
                    hi = omax;
                }

                if (double.IsNaN(lo) || double.IsInfinity(lo)) lo = 0;
                if (double.IsNaN(hi) || double.IsInfinity(hi)) hi = 0;

                minNew[j] = lo;
                maxNew[j] = hi;
            }

            lengthData.Min = minNew;
            lengthData.Max = maxNew;
        }
    }
}
