namespace SlidingRank.FastOps
{
    public class FastMath
    {
        private readonly float[] _sinTable;
        private readonly float[] _cosTable;
        private readonly float[] _expTable;
        private readonly float[] _logTable;
        private readonly int _tableSize;
        private readonly float _step;
        private readonly float _twoPi;

        public FastMath(int tableSize = 100000)
        {
            if (tableSize <= 0)
                throw new ArgumentException("Table size must be positive", nameof(tableSize));

            _tableSize = tableSize;
            _step = 2 * MathF.PI / tableSize;
            _twoPi = 2 * MathF.PI;

            _sinTable = new float[tableSize];
            _cosTable = new float[tableSize];
            _expTable = new float[tableSize * 2]; // для значений от -10 до 10
            _logTable = new float[tableSize];

            InitializeTables();
        }

        private void InitializeTables()
        {
            // Таблицы синуса и косинуса
            Parallel.For(0, _tableSize, i =>
            {
                float x = i * _step;
                _sinTable[i] = MathF.Sin(x);
                _cosTable[i] = MathF.Cos(x);
            });

            // Таблица экспоненты
            Parallel.For(0, _expTable.Length, i =>
            {
                float expX = -10 + i * 20f / _expTable.Length;
                _expTable[i] = MathF.Exp(expX);
            });

            // Таблица логарифма
            Parallel.For(1, _logTable.Length, i =>
            {
                float logX = 0.001f + i * 999.999f / _logTable.Length;
                _logTable[i] = MathF.Log(logX);
            });

            // Первый элемент логарифма
            _logTable[0] = MathF.Log(0.001f);
        }

        public float Sin(float x)
        {
            // Нормализуем в [0, 2π]
            x = x % _twoPi;
            if (x < 0) x += _twoPi;

            // Находим индекс
            int index = (int)(x / _step);

            if (index >= 0 && index < _tableSize - 1)
            {
                // Линейная интерполяция
                float x0 = index * _step;
                float x1 = (index + 1) * _step;
                float y0 = _sinTable[index];
                float y1 = _sinTable[index + 1];

                return y0 + (y1 - y0) * (x - x0) / _step;
            }

            return MathF.Sin(x);
        }

        public float Cos(float x)
        {
            x = x % _twoPi;
            if (x < 0) x += _twoPi;

            int index = (int)(x / _step);

            if (index >= 0 && index < _tableSize - 1)
            {
                float x0 = index * _step;
                float x1 = (index + 1) * _step;
                float y0 = _cosTable[index];
                float y1 = _cosTable[index + 1];

                return y0 + (y1 - y0) * (x - x0) / _step;
            }

            return MathF.Cos(x);
        }

        public float Exp(float x)
        {
            // Ограничиваем диапазон
            if (x < -10) return 0;
            if (x > 10) return float.PositiveInfinity;

            // Масштабируем в индекс таблицы
            float scaled = (x + 10) * _expTable.Length / 20;
            int index = (int)scaled;

            if (index >= 0 && index < _expTable.Length - 1)
            {
                float t = scaled - index;
                return _expTable[index] * (1 - t) + _expTable[index + 1] * t;
            }

            return MathF.Exp(x);
        }

        public float Log(float x)
        {
            if (x <= 0) return float.NaN;
            if (x < 0.001f) return MathF.Log(x);
            if (x > 1000) return MathF.Log(x);

            float scaled = (x - 0.001f) * _logTable.Length / 999.999f;
            int index = (int)scaled;

            if (index >= 0 && index < _logTable.Length - 1)
            {
                float t = scaled - index;
                return _logTable[index] * (1 - t) + _logTable[index + 1] * t;
            }

            return MathF.Log(x);
        }

        public float Tan(float x)
        {
            return Sin(x) / Cos(x);
        }

        public float Sqrt(float x)
        {
            return MathF.Sqrt(x);
        }

        public float Pow(float x, float y)
        {
            return MathF.Pow(x, y);
        }

        public float Atan2(float y, float x)
        {
            return MathF.Atan2(y, x);
        }

        public void Warmup()
        {
            // Прогреваем часто используемые значения
            Parallel.For(0, 1000, i =>
            {
                float angle = i * 0.01f;
                Sin(angle);
                Cos(angle);
                Exp(angle);
                Log(angle + 1);
            });
        }

        public float TableSize => _tableSize;
        public float Step => _step;
        public float MaxError => 0.001f; // Максимальная ожидаемая ошибка
    }
}