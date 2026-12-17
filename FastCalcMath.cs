using System;

namespace SlidingRank.FastCalc
{
    /// <summary>
    /// Методы для использования в Expression (чтобы компилятор узнал операции).
    /// В runtime evaluator может считать либо через Math,либо через таблицы.
    /// </summary>
    public static class FastCalcMath
    {
        public static double Sin(double x) => Math.Sin(x);
        public static double Cos(double x) => Math.Cos(x);
        public static double Exp(double x) => Math.Exp(x);
        public static double Log(double x) => Math.Log(x);

        public static double Abs(double x) => Math.Abs(x);
        public static double Min(double a, double b) => Math.Min(a, b);
        public static double Max(double a, double b) => Math.Max(a, b);

        public static double Clamp(double x, double lo, double hi)
        {
            if (x < lo) return lo;
            if (x > hi) return hi;
            return x;
        }
    }
}
