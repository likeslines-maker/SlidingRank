using SlidingRank.FastCalc;
using System;

namespace SlidingRank.FastCalc
{
    public sealed class FastCalcNOptions
    {
        // NEW:allow to force interpreter (disable IL)
        public bool EnableIl { get; init; } = true;

        // Fast-math tables
        public bool UseFastMathTables { get; init; } = true;
        public int TrigTableSize { get; init; } = 1 << 16;
        public double ExpMin { get; init; } = -16.0;
        public double ExpMax { get; init; } = 16.0;
        public int ExpTableSize { get; init; } = 1 << 16;
        public double LogMin { get; init; } = 1e-9;
        public double LogMax { get; init; } = 1e9;
        public int LogTableSize { get; init; } = 1 << 16;

        // Cache
        public bool EnableCache { get; init; } = false;
        public int QuantBitsPerVar { get; init; } = 12; // 1..16
        public long CacheMaxBytes { get; init; } = 512L  *1024 * 1024;
 public bool CacheThreadSafe { get; init; } = false;

        /// <summary>
        /// Диапазоны квантования по переменным (len == VarCount).
        /// Обязательны при EnableCache=true.
        /// </summary>
        public (double Min, double Max)[]? Ranges { get; init; }

        public void Validate(int varCount)
        {
            if (varCount <= 0) throw new ArgumentOutOfRangeException(nameof(varCount));

            if (UseFastMathTables)
            {
                if (TrigTableSize <= 1024) throw new ArgumentOutOfRangeException(nameof(TrigTableSize));
                if (ExpTableSize <= 1024) throw new ArgumentOutOfRangeException(nameof(ExpTableSize));
                if (LogTableSize <= 1024) throw new ArgumentOutOfRangeException(nameof(LogTableSize));
                if (!(ExpMin < ExpMax)) throw new ArgumentException("ExpMin must be < ExpMax");
                if (!(LogMin > 0 && LogMin < LogMax)) throw new ArgumentException("LogMin must be >0 and < LogMax");
            }

            if (EnableCache)
            {
                if (QuantBitsPerVar <= 0 || QuantBitsPerVar > 16)
                    throw new ArgumentOutOfRangeException(nameof(QuantBitsPerVar));

                if (CacheMaxBytes <= 0) throw new ArgumentOutOfRangeException(nameof(CacheMaxBytes));
                if (Ranges == null || Ranges.Length != varCount)
                    throw new ArgumentException("EnableCache=true requires Ranges with length == varCount.");
            }
        }
    }
}

