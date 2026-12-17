using System;

namespace SlidingRank.FastCalc
{
    internal sealed class QuantizerN
    {
        private readonly int _bits;
        private readonly ushort _levelsMinus1;
        private readonly double[] _min;
        private readonly double[] _scale;

        public int VarCount => _min.Length;

        public QuantizerN(int bits, (double Min, double Max)[] ranges)
        {
            if (bits <= 0 || bits > 16) throw new ArgumentOutOfRangeException(nameof(bits));
            if (ranges == null) throw new ArgumentNullException(nameof(ranges));
            if (ranges.Length == 0) throw new ArgumentException("ranges empty");

            _bits = bits;
            _levelsMinus1 = (ushort)((1 << bits) - 1);

            _min = new double[ranges.Length];
            _scale = new double[ranges.Length];

            for (int i = 0; i < ranges.Length; i++)
            {
                double lo = ranges[i].Min;
                double hi = ranges[i].Max;
                if (!(lo < hi)) throw new ArgumentException($"Bad range for var[{i}]:Min must be < Max");
                _min[i] = lo;
                _scale[i] = _levelsMinus1 / (hi - lo);
            }
        }

        private ushort Q(double x, int i)
        {
            if (!double.IsFinite(x)) x = 0;
            double v = (x - _min[i]) * _scale[i];
            int qi = (int)Math.Round(v);
            if (qi < 0) qi = 0;
            if (qi > _levelsMinus1) qi = _levelsMinus1;
            return (ushort)qi;
        }

        public ulong Key(ReadOnlySpan<double> vars)
        {
            if (vars.Length != VarCount) throw new ArgumentException("vars length mismatch");

            // Hash quantized vector into 64-bit key (FNV-1a)
            const ulong offset = 14695981039346656037UL;
            const ulong prime = 1099511628211UL;

            ulong h = offset;
            for (int i = 0; i < vars.Length; i++)
            {
                ushort q = Q(vars[i], i);
                h ^= q;
                h *= prime;
            }
            return h;
        }

        public ulong KeyFromFlat(ReadOnlySpan<double> flat, int baseIndex)
        {
            // flat contains rows*VarCount; baseIndex is start of row
            const ulong offset = 14695981039346656037UL;
            const ulong prime = 1099511628211UL;

            ulong h = offset;
            for (int i = 0; i < VarCount; i++)
            {
                ushort q = Q(flat[baseIndex + i], i);
                h ^= q;
                h *= prime;
            }
            return h;
        }
    }
}
