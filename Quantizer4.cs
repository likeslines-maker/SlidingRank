using System;

namespace SlidingRank.FastCalc
{
    internal readonly struct Quantizer4
    {
        private readonly int _bits;
        private readonly ushort _levelsMinus1;

        private readonly double _fMin, _fScale;
        private readonly double _rMin, _rScale;
        private readonly double _tMin, _tScale;
        private readonly double _eMin, _eScale;

        public Quantizer4(int bits, (double Min, double Max) f, (double Min, double Max) r, (double Min, double Max) t, (double Min, double Max) e)
        {
            _bits = bits;
            _levelsMinus1 = (ushort)((1 << bits) - 1);

            (_fMin, _fScale) = Build(f, bits);
            (_rMin, _rScale) = Build(r, bits);
            (_tMin, _tScale) = Build(t, bits);
            (_eMin, _eScale) = Build(e, bits);
        }

        private static (double Min, double Scale) Build((double Min, double Max) range, int bits)
        {
            double min = range.Min;
            double max = range.Max;
            if (!(min < max)) throw new ArgumentException("Quantization range Min must be < Max.");
            double levelsMinus1 = (1 << bits) - 1;
            double scale = levelsMinus1 / (max - min);
            return (min, scale);
        }

        private ushort Q(double x, double min, double scale)
        {
            double v = (x - min) * scale;
            int qi = (int)Math.Round(v);
            if (qi < 0) qi = 0;
            if (qi > _levelsMinus1) qi = _levelsMinus1;
            return (ushort)qi;
        }

        public ulong Key(double f, double r, double t, double e)
        {
            // pack 4*bits into ulong (bits<=16 ok)
            ulong k0 = Q(f, _fMin, _fScale);
            ulong k1 = Q(r, _rMin, _rScale);
            ulong k2 = Q(t, _tMin, _tScale);
            ulong k3 = Q(e, _eMin, _eScale);

            int b = _bits;
            return (k0) | (k1 << b) | (k2 << (2 * b)) | (k3 << (3 * b));
        }
    }
}
