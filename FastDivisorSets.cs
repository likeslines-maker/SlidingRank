using System;
using System.Collections.Generic;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Набор заранее подготовленных signed-делителей.
    /// Удобно,когда у вас 5..50 фиксированных divisor и очень много операций деления.
    /// </summary>
    public sealed class FastDivisorSetI32
    {
        private readonly int[] _d;
        private readonly FastDivisorI32[] _fd;

        public int Count => _d.Length;

        public FastDivisorSetI32(params int[] divisors)
        {
            if (divisors == null) throw new ArgumentNullException(nameof(divisors));
            if (divisors.Length == 0) throw new ArgumentException("divisors must be non-empty.", nameof(divisors));

            _d = new int[divisors.Length];
            _fd = new FastDivisorI32[divisors.Length];

            for (int i = 0; i < divisors.Length; i++)
            {
                if (divisors[i] == 0) throw new DivideByZeroException();
                _d[i] = divisors[i];
                _fd[i] = new FastDivisorI32(divisors[i]);
            }
        }

        /// <summary>
        /// Найти подготовленный делитель. Для маленьких наборов линейный поиск быстрее Dictionary.
        /// </summary>
        public FastDivisorI32 Get(int divisor)
        {
            for (int i = 0; i < _d.Length; i++)
                if (_d[i] == divisor) return _fd[i];

            throw new KeyNotFoundException($"Divisor not found:{divisor}");
        }

        public int Divide(int n, int divisor) => Get(divisor).Divide(n);
        public int Mod(int n, int divisor) => Get(divisor).Mod(n);
        public (int Quotient, int Remainder) DivRem(int n, int divisor) => Get(divisor).DivRem(n);
    }

    public sealed class FastDivisorSetI64
    {
        private readonly long[] _d;
        private readonly FastDivisorI64[] _fd;

        public int Count => _d.Length;

        public FastDivisorSetI64(params long[] divisors)
        {
            if (divisors == null) throw new ArgumentNullException(nameof(divisors));
            if (divisors.Length == 0) throw new ArgumentException("divisors must be non-empty.", nameof(divisors));

            _d = new long[divisors.Length];
            _fd = new FastDivisorI64[divisors.Length];

            for (int i = 0; i < divisors.Length; i++)
            {
                if (divisors[i] == 0) throw new DivideByZeroException();
                _d[i] = divisors[i];
                _fd[i] = new FastDivisorI64(divisors[i]);
            }
        }

        public FastDivisorI64 Get(long divisor)
        {
            for (int i = 0; i < _d.Length; i++)
                if (_d[i] == divisor) return _fd[i];

            throw new KeyNotFoundException($"Divisor not found:{divisor}");
        }

        public long Divide(long n, long divisor) => Get(divisor).Divide(n);
        public long Mod(long n, long divisor) => Get(divisor).Mod(n);
        public (long Quotient, long Remainder) DivRem(long n, long divisor) => Get(divisor).DivRem(n);
    }
}
