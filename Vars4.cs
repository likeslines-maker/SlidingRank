namespace SlidingRank.FastCalc
{
    /// <summary>4 переменные для выражения (как в вашем примере:f,r,t,er).</summary>
    public readonly struct Vars4
    {
        public double F { get; init; }
        public double R { get; init; }
        public double T { get; init; }
        public double Er { get; init; }

        public Vars4(double f, double r, double t, double er)
        {
            F = f; R = r; T = t; Er = er;
        }
    }
}
