using System;
using System.Runtime.CompilerServices;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Быстрый делитель для ulong/uint на константный divisor через reciprocal (Barrett-like).
    /// Предвычисление делает деление один раз,дальше только mul+shift и 0..2 корректировки.
    /// </summary>
    public readonly struct FastDivisorU64
    {
        public readonly ulong Divisor;

        // floor(2^64 / d) for d>1; for d==1 unused
        public readonly ulong Reciprocal;

        public FastDivisorU64(ulong divisor)
        {
            if (divisor == 0) throw new DivideByZeroException();
            Divisor = divisor;

            if (divisor == 1)
            {
                Reciprocal = 0;
            }
            else
            {
                // ВАЖНО:каст ПОСЛЕ деления,а не до него!
                // (UInt128.One << 64) == 2^64
                Reciprocal = (ulong)(((UInt128)1 << 64) / divisor);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public ulong Divide(ulong n)
        {
            ulong d = Divisor;
            if (d == 1) return n;

            // q0 = high64(n * reciprocal)
            ulong q = (ulong)(((UInt128)n * Reciprocal) >> 64);

            // Коррекция вниз (если вдруг переоценили)
            // (обычно 0 раз,но безопасно)
            UInt128 prod = (UInt128)q * d;
            if (prod > n)
            {
                q--;
                prod -= d;
            }

            // r = n - q*d
            ulong r = (ulong)(n - prod);

            // Коррекция вверх (обычно 0..1 раз; держим 2 шага для safety)
            if (r >= d)
            {
                r -= d;
                q++;
                if (r >= d)
                {
                    // крайне редко (теоретически)
                    q++;
                }
            }

            return q;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public ulong Mod(ulong n)
        {
            ulong q = Divide(n);
            return n - q * Divisor;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public (ulong Quotient, ulong Remainder) DivRem(ulong n)
        {
            ulong q = Divide(n);
            ulong r = n - q * Divisor;
            return (q, r);
        }
    }

    /// <summary>
    /// Быстрый делитель для uint (через U64,чтобы использовать UInt128).
    /// </summary>
    public readonly struct FastDivisorU32
    {
        public readonly uint Divisor;
        private readonly FastDivisorU64 _u64;

        public FastDivisorU32(uint divisor)
        {
            if (divisor == 0) throw new DivideByZeroException();
            Divisor = divisor;
            _u64 = new FastDivisorU64(divisor);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public uint Divide(uint n) => (uint)_u64.Divide(n);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public uint Mod(uint n)
        {
            uint q = Divide(n);
            return n - q * Divisor;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public (uint Quotient, uint Remainder) DivRem(uint n)
        {
            uint q = Divide(n);
            uint r = n - q * Divisor;
            return (q, r);
        }
    }

    public static class FastDiv
    {
        public static ulong DivideConst(ulong n, ulong divisor)
        => new FastDivisorU64(divisor).Divide(n);

        public static uint DivideConst(uint n, uint divisor)
        => new FastDivisorU32(divisor).Divide(n);

        public static ulong ModConst(ulong n, ulong divisor)
        => new FastDivisorU64(divisor).Mod(n);

        public static uint ModConst(uint n, uint divisor)
        => new FastDivisorU32(divisor).Mod(n);
    }



/// <summary>
/// Быстрый делитель для uint.
/// Реализация через U64 чтобы переиспользовать UInt128.
/// </summary>

}
