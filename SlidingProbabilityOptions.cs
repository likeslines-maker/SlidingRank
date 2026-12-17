using System;

namespace SlidingRank.ML
{
    /// <summary>
    /// Настройки расчёта вероятностей (максимально качественный режим:KNN/LSH + сглаживание + blend).
    /// </summary>
    public sealed class SlidingProbabilityOptions
    {
        /// <summary>Число соседей для KNN-голосования (качество растёт до разумного предела).</summary>
        public int K { get; init; } = 32;

        /// <summary>
        /// Если true и есть LSH индекс — используем кандидатов из LSH; иначе fallback на полный перебор.
        /// Для качества обычно true.
        /// </summary>
        public bool UseLshIfAvailable { get; init; } = true;

        /// <summary>
        /// Максимум кандидатов из LSH (если 0 — используем config.MaxCandidates).
        /// Для качества на больших размерностях ставьте 2000..20000.
        /// </summary>
        public int MaxCandidatesOverride { get; init; } = 0;

        /// <summary>
        /// Вес по расстоянию:w = exp(-d2 / (2*sigma^2)).
        /// Чем меньше sigma — тем сильнее доминируют ближайшие; для качества 8..32 часто норм.
        /// </summary>
        public double Sigma { get; init; } = 16.0;

        /// <summary>
        /// Бета-сглаживание вероятности к baseRate.
        /// alpha = PriorStrengthbaseRate; beta = PriorStrength(1-baseRate).
        /// Для качества:2..20 (зависит от шума).
        /// </summary>
        public double PriorStrength { get; init; } = 6.0;

        /// <summary>
        /// Если есть точное попадание в таблицу (LabelCounts по ключу),
        /// можно смешивать table-proba и knn-proba.
        /// </summary>
        public bool BlendTableAndKnnWhenTableHit { get; init; } = true;

        /// <summary>
        /// Насколько сильно доверять KNN при blend (эффективное число наблюдений KNN = KnnBlendStrength*Kused).
        /// Для качества:1.0..5.0.
        /// </summary>
        public double KnnBlendStrength { get; init; } = 2.0;

        /// <summary>
        /// Минимальная сумма весов,чтобы считать KNN оценку валидной.
        /// </summary>
        public double MinTotalWeight { get; init; } = 1e-9;

        /// <summary>Защита от некорректных значений.</summary>
        internal void Validate()
        {
            if (K <= 0) throw new ArgumentOutOfRangeException(nameof(K));
            if (Sigma <= 0) throw new ArgumentOutOfRangeException(nameof(Sigma));
            if (PriorStrength < 0) throw new ArgumentOutOfRangeException(nameof(PriorStrength));
            if (KnnBlendStrength < 0) throw new ArgumentOutOfRangeException(nameof(KnnBlendStrength));
            if (MinTotalWeight < 0) throw new ArgumentOutOfRangeException(nameof(MinTotalWeight));
        }
    }
}
