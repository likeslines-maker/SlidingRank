using System;

namespace SlidingRank.FastCalc
{
    public sealed class FastCalcOptions
    {
        // Fast-math tables
        public bool UseFastMathTables { get; init; } = true;

        /// <summary>
        /// Размер таблицы sin/cos (по кругу 2π). Обычно 2^16..2^18.
        /// </summary>
        public int TrigTableSize { get; init; } = 1 << 16;

        /// <summary>Exp table range [ExpMin..ExpMax].</summary>
        public double ExpMin { get; init; } = -16.0;
        public double ExpMax { get; init; } = 16.0;
        public int ExpTableSize { get; init; } = 1 << 16;

        /// <summary>Log table range [LogMin..LogMax].</summary>
        public double LogMin { get; init; } = 1e-9;
        public double LogMax { get; init; } = 1e9;
        public int LogTableSize { get; init; } = 1 << 16;

        // Cache
        public bool EnableCache { get; init; } = false;

        /// <summary>Квантование входов (бит на переменную). 0 = выключить кэш.</summary>
        public int QuantBitsPerVar { get; init; } = 12; // 8..16 typical

        /// <summary>
        /// Диапазоны для квантования. Нужны,если EnableCache=true.
        /// Если не заданы — кэш будет автоматически выключен (чтобы не давать “плохую” квантовку).
        /// </summary>
        public (double Min, double Max)? RangeF { get; init; }
        public (double Min, double Max)? RangeR { get; init; }
        public (double Min, double Max)? RangeT { get; init; }
        public (double Min, double Max)? RangeEr { get; init; }

        /// <summary>Ограничение памяти кэша (байт). До ~2ГБ возможно,но зависит от конфигурации GC.</summary>
        public long CacheMaxBytes { get; init; } = 512L  *1024 * 1024;

 /// <summary>Потокобезопасность кэша (простая,с полосами). Чуть медленнее.</summary>
 public bool CacheThreadSafe { get; init; } = false;

        public void Validate()
        {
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
                    throw new ArgumentOutOfRangeException(nameof(QuantBitsPerVar), "Use 1..16");

                if (CacheMaxBytes <= 0) throw new ArgumentOutOfRangeException(nameof(CacheMaxBytes));

                // require ranges
                if (RangeF is null || RangeR is null || RangeT is null || RangeEr is null)
                    throw new ArgumentException("EnableCache=true requires RangeF/RangeR/RangeT/RangeEr");
            }
        }
    }
}
