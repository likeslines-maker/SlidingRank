using SlidingRank.Core;

namespace SlidingRank.Numeric
{
    public class FloatDecomposer : IRankDecomposer<float>
    {
        private readonly int _base;
        private readonly int _precision;

        public FloatDecomposer(int @base = 10, int precision = 6)
        {
            if (@base <= 0)
                throw new ArgumentException("Base must be positive", nameof(@base));
            if (precision <= 0)
                throw new ArgumentException("Precision must be positive", nameof(precision));

            _base = @base;
            _precision = precision;
        }

        public IEnumerable<RankBlock> Decompose(float value)
        {
            bool isNegative = value < 0;
            float absValue = Math.Abs(value);

            // Целая часть
            int integerPart = (int)absValue;
            float fractionalPart = absValue - integerPart;

            // Разложение целой части
            var integerBlocks = DecomposeInteger(integerPart, 0);
            foreach (var block in integerBlocks)
                yield return block;

            // Разложение дробной части
            for (int i = 1; i <= _precision; i++)
            {
                fractionalPart *= _base;
                int digit = (int)fractionalPart;
                fractionalPart -= digit;

                // ИЗМЕНЕНИЕ: убрали weight из конструктора
                yield return new RankBlock(-i, digit);

                if (Math.Abs(fractionalPart) < float.Epsilon)
                    break;
            }

            // Если число отрицательное, добавляем специальный блок
            if (isNegative)
            {
                // ИЗМЕНЕНИЕ: используем только rank и value
                yield return new RankBlock(int.MinValue, -1);
            }
        }

        private IEnumerable<RankBlock> DecomposeInteger(int value, int startRank)
        {
            if (value == 0)
            {
                // ИЗМЕНЕНИЕ: убрали weight
                yield return new RankBlock(startRank, 0);
                yield break;
            }

            int rank = startRank;
            int v = Math.Abs(value);

            while (v > 0)
            {
                int digit = v % _base;
                // ИЗМЕНЕНИЕ: убрали weight
                yield return new RankBlock(rank, digit);
                v /= _base;
                rank++;
            }
        }

        public float Compose(IEnumerable<RankBlock> blocks)
        {
            float result = 0;
            bool isNegative = false;

            foreach (var block in blocks)
            {
                if (block.Rank == int.MinValue && block.Value == -1)
                {
                    isNegative = true;
                    continue;
                }

                // Вычисляем вес через Math.Pow(_base, block.Rank)
                result += block.Value * (float)Math.Pow(_base, block.Rank);
            }

            return isNegative ? -result : result;
        }

        public int GetBase() => _base;

        public int Precision => _precision;
    }
}