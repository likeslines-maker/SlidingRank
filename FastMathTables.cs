using System;

namespace SlidingRank.FastCalc
{
    internal sealed class FastMathTables
    {
        private readonly double[] _sin;
        private readonly double[] _cos;

        private readonly double[] _exp;
        private readonly double _expMin, _expStep, _expInvStep;

        private readonly double[] _log;
        private readonly double _logMin, _logMax, _logStep, _logInvStep;

        public FastMathTables(FastCalcOptions opt)
        {
            // trig tables over [0,2π)
            int nTrig = opt.TrigTableSize;
            _sin = new double[nTrig];
            _cos = new double[nTrig];
            double step = 2.0 * Math.PI / nTrig;
            for (int i = 0; i < nTrig; i++)
            {
                double x = i * step;
                _sin[i] = Math.Sin(x);
                _cos[i] = Math.Cos(x);
            }

            // exp table over [ExpMin..ExpMax]
            _expMin = opt.ExpMin;
            double expMax = opt.ExpMax;
            int nExp = opt.ExpTableSize;
            _exp = new double[nExp];
            _expStep = (expMax - _expMin) / (nExp - 1);
            _expInvStep = 1.0 / _expStep;
            for (int i = 0; i < nExp; i++)
                _exp[i] = Math.Exp(_expMin + i * _expStep);

            // log table over [LogMin..LogMax] (linear in x; for wide ranges this is approximate)
            _logMin = opt.LogMin;
            _logMax = opt.LogMax;
            int nLog = opt.LogTableSize;
            _log = new double[nLog];
            _logStep = (_logMax - _logMin) / (nLog - 1);
            _logInvStep = 1.0 / _logStep;
            for (int i = 0; i < nLog; i++)
                _log[i] = Math.Log(_logMin + i * _logStep);
        }

        public double Sin(double x)
        {
            // wrap to [0,2π)
            double t = x % (2.0 * Math.PI);
            if (t < 0) t += 2.0 * Math.PI;

            double idx = t*(_sin.Length / (2.0  *Math.PI));
            int i = (int)idx;
            double frac = idx - i;

            int i2 = i + 1;
            if (i2 >= _sin.Length) i2 = 0;

            return _sin[i] + (_sin[i2] - _sin[i]) * frac;
        }

        public double Cos(double x)
        {
            double t = x % (2.0 * Math.PI);
            if (t < 0) t += 2.0 * Math.PI;

            double idx = t*(_cos.Length / (2.0  *Math.PI));
            int i = (int)idx;
            double frac = idx - i;

            int i2 = i + 1;
            if (i2 >= _cos.Length) i2 = 0;

            return _cos[i] + (_cos[i2] - _cos[i]) * frac;
        }

        public double Exp(double x)
        {
            if (x <= _expMin) return _exp[0];
            double expMax = _expMin + _expStep * (_exp.Length - 1);
            if (x >= expMax) return _exp[^1];

            double idx = (x - _expMin) * _expInvStep;
            int i = (int)idx;
            double frac = idx - i;

            return _exp[i] + (_exp[i + 1] - _exp[i]) * frac;
        }

        public double Log(double x)
        {
            if (x <= 0) return double.NaN;
            if (x <= _logMin) return _log[0];
            if (x >= _logMax) return _log[^1];

            double idx = (x - _logMin) * _logInvStep;
            int i = (int)idx;
            double frac = idx - i;

            return _log[i] + (_log[i + 1] - _log[i]) * frac;
        }
    }
}
