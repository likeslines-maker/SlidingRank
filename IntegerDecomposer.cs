using SlidingRank.Core;

namespace SlidingRank.Numeric
{
    public class IntegerDecomposer : IRankDecomposer<int>
    {
        private readonly int _base;

        public IntegerDecomposer(int @base = 10)
        {
            if (@base <= 0)
                throw new ArgumentException("Base must be positive", nameof(@base));
            _base = @base;
        }

        // Существующий метод для совместимости
        public IEnumerable<RankBlock> Decompose(int value)
        {
            if (value == 0)
            {
                yield return new RankBlock(0, 0);
                yield break;
            }

            int rank = 0;
            int v = Math.Abs(value);

            while (v > 0)
            {
                int digit = v % _base;
                yield return new RankBlock(rank, digit);
                v /= _base;
                rank++;
            }
        }

        // Быстрый метод без аллокаций
        public int DecomposeToSpan(int value, Span<int> digits)
        {
            if (value == 0)
            {
                digits[0] = 0;
                return 1;
            }

            int count = 0;
            int v = Math.Abs(value);

            while (v > 0)
            {
                digits[count++] = v % _base;
                v /= _base;
            }

            return count;
        }

        // Быстрый метод для заранее известного количества цифр
        public int DecomposeToArray(int value, int[] digits)
        {
            if (value == 0)
            {
                digits[0] = 0;
                return 1;
            }

            int count = 0;
            int v = Math.Abs(value);

            while (v > 0)
            {
                digits[count++] = v % _base;
                v /= _base;
            }

            return count;
        }

        // Получить только цифры как массив
        public int[] GetDigitsArray(int value)
        {
            if (value == 0) return new int[] { 0 };

            int digitCount = GetDigitCount(value);
            int[] digits = new int[digitCount];

            int v = Math.Abs(value);
            for (int i = 0; i < digitCount; i++)
            {
                digits[i] = v % _base;
                v /= _base;
            }

            return digits;
        }

        public int Compose(IEnumerable<RankBlock> blocks)
        {
            int result = 0;
            foreach (var block in blocks)
            {
                result += block.Value * (int)Math.Pow(_base, block.Rank);
            }
            return result;
        }

        public int GetBase() => _base;

        // ПАТЧ 3: Заменён Math.Log на быстрый цикл
        public int GetDigitCount(int value)
        {
            if (value == 0) return 1;

            int count = 0;
            int v = Math.Abs(value);

            while (v > 0)
            {
                v /= _base;
                count++;
            }

            return count;
        }
    }
}