using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Утилиты base-10 поверх PowTables + FastDivisor (signed).
    /// </summary>
    public static class FastDecimalOps
    {
        /// <summary>
        /// Количество десятичных цифр у int (для отрицательных считает по модулю,0 -> 1).
        /// Быстро (без логарифмов).
        /// </summary>
        public static int DigitCount(int x)
        {
            // handle MinValue safely by using long
            long n = x;
            if (n < 0) n = -n;

            if (n < 10) return 1;
            if (n < 100) return 2;
            if (n < 1_000) return 3;
            if (n < 10_000) return 4;
            if (n < 100_000) return 5;
            if (n < 1_000_000) return 6;
            if (n < 10_000_000) return 7;
            if (n < 100_000_000) return 8;
            if (n < 1_000_000_000) return 9;
            return 10;
        }

        /// <summary>
        /// Количество десятичных цифр у long (0 -> 1).
        /// </summary>
        public static int DigitCount(long x)
        {
            // handle MinValue without overflow
            ulong n = x >= 0 ? (ulong)x : (ulong)(~x) + 1UL;

            if (n < 10UL) return 1;
            if (n < 100UL) return 2;
            if (n < 1_000UL) return 3;
            if (n < 10_000UL) return 4;
            if (n < 100_000UL) return 5;
            if (n < 1_000_000UL) return 6;
            if (n < 10_000_000UL) return 7;
            if (n < 100_000_000UL) return 8;
            if (n < 1_000_000_000UL) return 9;
            if (n < 10_000_000_000UL) return 10;
            if (n < 100_000_000_000UL) return 11;
            if (n < 1_000_000_000_000UL) return 12;
            if (n < 10_000_000_000_000UL) return 13;
            if (n < 100_000_000_000_000UL) return 14;
            if (n < 1_000_000_000_000_000UL) return 15;
            if (n < 10_000_000_000_000_000UL) return 16;
            if (n < 100_000_000_000_000_000UL) return 17;
            if (n < 1_000_000_000_000_000_000UL) return 18;
            return 19;
        }

        /// <summary>
        /// Разбивает число на (hi,lo) по основанию 10^k:
        /// x = hi * 10^k + lo
        /// где lo имеет знак x (семантика C# остатка).
        /// </summary>
        public static (int Hi, int Lo) SplitByPow10(int x, int k)
        {
            if (k < 0 || k > 9) throw new ArgumentOutOfRangeException(nameof(k));
            var div = FastPow10Dividers.Div10Int(k);
            var (q, r) = div.DivRem(x);
            return (q, r);
        }

        public static (long Hi, long Lo) SplitByPow10(long x, int k)
        {
            if (k < 0 || k > 18) throw new ArgumentOutOfRangeException(nameof(k));
            var div = FastPow10Dividers.Div10Long(k);
            var (q, r) = div.DivRem(x);
            return (q, r);
        }

        /// <summary>
        /// Абсолютный остаток по 10^k (удобно для форматирования блоков).
        /// Возвращает 0..10^k-1.
        /// </summary>
        public static int ModPow10Abs(int x, int k)
        {
            if (k < 0 || k > 9) throw new ArgumentOutOfRangeException(nameof(k));
            var div = FastPow10Dividers.Div10Int(k);
            int r = div.Mod(x);
            // C# remainder keeps dividend sign,so take abs safely
            return r >= 0 ? r : -r;
        }
    }
}
