using System;
using System.Linq.Expressions;

namespace SlidingRank.FastCalc
{
    public static class FastCalc
    {
        public static FastCalc4 Compile4(Expression<Func<Vars4, double>> expr, FastCalcOptions options)
        => FastCalc4.Compile(expr, options);
    }
}
