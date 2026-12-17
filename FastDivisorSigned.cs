using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Fast signed divisor for long (trunc toward zero,like C#).
    /// Uses:
    /// - power-of-two fast path with correction for negatives
    /// - otherwise unsigned reciprocal division on abs values + sign restore
    /// </summary>
    public readonly struct FastDivisorI64
    {
        public readonly long Divisor;

        private readonly ulong _absD;
        private readonly bool _isPow2;
        private readonly int _shift; // valid if _isPow2
        private readonly ulong _mask; // absD-1 if pow2

        private readonly FastDivisorU64 _uDiv; // for absD (only meaningful if not pow2)

        public FastDivisorI64(long divisor)
        {
            if (divisor == 0) throw new DivideByZeroException();
            Divisor = divisor;

            _absD = AbsToU64(divisor);

            _isPow2 = _absD != 0 && (_absD & (_absD - 1)) == 0;
            if (_isPow2)
            {
                _shift = BitOperations.TrailingZeroCount(_absD);
                _mask = _absD - 1;
                _uDiv = default;
            }
            else
            {
                _shift = 0;
                _mask = 0;
                _uDiv = new FastDivisorU64(_absD);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public long Divide(long n)
        {
            if (Divisor == 1) return n;
            if (Divisor == -1) return unchecked(-n); // matches C# overflow behavior for MinValue

            if (_isPow2)
                return DivideByPow2(n);

            // general path:|n| / |d|,restore sign
            ulong absN = AbsToU64(n);
            ulong qU = _uDiv.Divide(absN);

            // sign of quotient is (n ^ d) negative?
            bool neg = (n ^ Divisor) < 0;
            return neg ? unchecked(-(long)qU) : (long)qU;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public long Mod(long n)
        {
            // r = n - q*d (C# semantics)
            long q = Divide(n);
            return unchecked(n - q * Divisor);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public (long Quotient, long Remainder) DivRem(long n)
        {
            long q = Divide(n);
            long r = unchecked(n - q * Divisor);
            return (q, r);
        }

        // ---------- helpers ----------
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private long DivideByPow2(long n)
        {
            // divisor magnitude = 2^shift
            // For positive divisor:
            // q0 = n >> shift (arithmetic shift,rounds toward -inf)
            // If n < 0 and has remainder -> q0++ to round toward zero.
            long q = n >> _shift;

            if (n < 0)
            {
                // remainder exists if any low bits set in |n|
                // Use absN & mask != 0 to detect non-multiple of 2^k.
                ulong absN = AbsToU64(n);
                if ((absN & _mask) != 0)
                    q += 1;
            }

            // apply sign of divisor
            if (Divisor < 0) q = unchecked(-q);
            return q;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong AbsToU64(long x)
        {
            // correct for MinValue without overflow
            return x >= 0 ? (ulong)x : (ulong)(~x) + 1UL;
        }
    }

    /// <summary>
    /// Fast signed divisor for int (trunc toward zero,like C#).
    /// </summary>
    public readonly struct FastDivisorI32
    {
        public readonly int Divisor;

        private readonly uint _absD;
        private readonly bool _isPow2;
        private readonly int _shift;
        private readonly uint _mask;

        private readonly FastDivisorU32 _uDiv; // for absD if not pow2

        public FastDivisorI32(int divisor)
        {
            if (divisor == 0) throw new DivideByZeroException();
            Divisor = divisor;

            _absD = AbsToU32(divisor);

            _isPow2 = _absD != 0 && (_absD & (_absD - 1)) == 0;
            if (_isPow2)
            {
                _shift = BitOperations.TrailingZeroCount(_absD);
                _mask = _absD - 1;
                _uDiv = default;
            }
            else
            {
                _shift = 0;
                _mask = 0;
                _uDiv = new FastDivisorU32(_absD);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int Divide(int n)
        {
            if (Divisor == 1) return n;
            if (Divisor == -1) return unchecked(-n); // matches C# overflow behavior for MinValue

            if (_isPow2)
                return DivideByPow2(n);

            uint absN = AbsToU32(n);
            uint qU = _uDiv.Divide(absN);

            bool neg = (n ^ Divisor) < 0;
            return neg ? unchecked(-(int)qU) : (int)qU;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public int Mod(int n)
        {
            int q = Divide(n);
            return unchecked(n - q * Divisor);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public (int Quotient, int Remainder) DivRem(int n)
        {
            int q = Divide(n);
            int r = unchecked(n - q * Divisor);
            return (q, r);
        }

        // ---------- helpers ----------
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private int DivideByPow2(int n)
        {
            int q = n >> _shift;

            if (n < 0)
            {
                uint absN = AbsToU32(n);
                if ((absN & _mask) != 0)
                    q += 1;
            }

            if (Divisor < 0) q = unchecked(-q);
            return q;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static uint AbsToU32(int x)
        {
            return x >= 0 ? (uint)x : (uint)(~x) + 1U;
        }
    }

    /// <summary>
    /// Convenience API:создавайте FastDivisorI32/I64 один раз и используйте в цикле.
    /// </summary>
    public static class FastDivSigned
    {
        public static int DivideConst(int n, int divisor) => new FastDivisorI32(divisor).Divide(n);
        public static long DivideConst(long n, long divisor) => new FastDivisorI64(divisor).Divide(n);

        public static int ModConst(int n, int divisor) => new FastDivisorI32(divisor).Mod(n);
        public static long ModConst(long n, long divisor) => new FastDivisorI64(divisor).Mod(n);
    }
}
