using System;
using System.Buffers;
using System.Linq.Expressions;

namespace SlidingRank.FastCalc
{
    public sealed class FastCalc4
    {
        private readonly Instr[] _code;
        private readonly FastMathTables? _tables;

        private readonly bool _cacheEnabled;
        private readonly Quantizer4 _q;
        private readonly QuantizedCache? _cache;

        private FastCalc4(Instr[] code, FastMathTables? tables, bool cacheEnabled, Quantizer4 q, QuantizedCache? cache)
        {
            _code = code;
            _tables = tables;
            _cacheEnabled = cacheEnabled;
            _q = q;
            _cache = cache;
        }

        public static FastCalc4 Compile(Expression<Func<Vars4, double>> expr, FastCalcOptions options)
        {
            if (options == null) throw new ArgumentNullException(nameof(options));
            options.Validate();

            var code = FastCalcCompiler.Compile(expr);

            FastMathTables? tables = options.UseFastMathTables ? new FastMathTables(options) : null;

            bool cacheEnabled = false;
            Quantizer4 q = default;
            QuantizedCache? cache = null;

            if (options.EnableCache && options.QuantBitsPerVar > 0)
            {
                // quantizer requires ranges (validated)
                q = new Quantizer4(
                options.QuantBitsPerVar,
                options.RangeF!.Value,
                options.RangeR!.Value,
                options.RangeT!.Value,
                options.RangeEr!.Value);

                // capacity based on bytes budget
                // approx bytes per entry:keys(8)+values(8)+states(1) ~= 17 -> round to 24 for overhead
                long bytesPerEntry = 24;
                long cap = options.CacheMaxBytes / bytesPerEntry;

                // power of two,cap at int
                int capacity = NextPow2((int)Math.Min(int.MaxValue, Math.Max(1024, cap)));
                cache = new QuantizedCache(capacity, options.CacheThreadSafe);
                cacheEnabled = true;
            }

            return new FastCalc4(code, tables, cacheEnabled, q, cache);
        }

        public double Eval(double f, double r, double t, double er)
        {
            if (_cacheEnabled)
            {
                ulong key = _q.Key(f, r, t, er);
                if (_cache!.TryGet(key, out double v)) return v;

                double res = EvalCore(f, r, t, er);
                _cache.Set(key, res);
                return res;
            }

            return EvalCore(f, r, t, er);
        }

        public void EvalBatch(
        ReadOnlySpan<double> f,
        ReadOnlySpan<double> r,
        ReadOnlySpan<double> t,
        ReadOnlySpan<double> er,
        Span<double> dst)
        {
            int n = f.Length;
            if (r.Length != n || t.Length != n || er.Length != n || dst.Length < n)
                throw new ArgumentException("Batch length mismatch.");

            for (int i = 0; i < n; i++)
                dst[i] = Eval(f[i], r[i], t[i], er[i]);
        }

        private double EvalCore(double f, double r, double t, double er)
        {
            // stack size <= instructions count
            Span<double> stack = _code.Length <= 256
            ? stackalloc double[_code.Length]
            : new double[_code.Length]; // rare

            int sp = 0;

            for (int ip = 0; ip < _code.Length; ip++)
            {
                var ins = _code[ip];

                switch (ins.Op)
                {
                    case OpCode.PushVarF: stack[sp++] = f; break;
                    case OpCode.PushVarR: stack[sp++] = r; break;
                    case OpCode.PushVarT: stack[sp++] = t; break;
                    case OpCode.PushVarEr: stack[sp++] = er; break;

                    case OpCode.PushConst: stack[sp++] = ins.Arg; break;

                    case OpCode.Add:
                        {
                            double b = stack[--sp];
                            double a = stack[--sp];
                            stack[sp++] = a + b;
                            break;
                        }
                    case OpCode.Sub:
                        {
                            double b = stack[--sp];
                            double a = stack[--sp];
                            stack[sp++] = a - b;
                            break;
                        }
                    case OpCode.Mul:
                        {
                            double b = stack[--sp];
                            double a = stack[--sp];
                            stack[sp++] = a * b;
                            break;
                        }

                    case OpCode.AddConst:
                        stack[sp - 1] = stack[sp - 1] + ins.Arg;
                        break;
                    case OpCode.SubConst:
                        stack[sp - 1] = stack[sp - 1] - ins.Arg;
                        break;
                    case OpCode.MulConst:
                        stack[sp - 1] = stack[sp - 1] * ins.Arg;
                        break;

                    case OpCode.DivConstInv:
                        stack[sp - 1] = stack[sp - 1] * ins.Arg;
                        break;

                    case OpCode.Neg:
                        stack[sp - 1] = -stack[sp - 1];
                        break;

                    case OpCode.Abs:
                        stack[sp - 1] = Math.Abs(stack[sp - 1]);
                        break;

                    case OpCode.Sin:
                        {
                            double x = stack[sp - 1];
                            stack[sp - 1] = _tables != null ? _tables.Sin(x) : Math.Sin(x);
                            break;
                        }
                    case OpCode.Cos:
                        {
                            double x = stack[sp - 1];
                            stack[sp - 1] = _tables != null ? _tables.Cos(x) : Math.Cos(x);
                            break;
                        }
                    case OpCode.Exp:
                        {
                            double x = stack[sp - 1];
                            stack[sp - 1] = _tables != null ? _tables.Exp(x) : Math.Exp(x);
                            break;
                        }
                    case OpCode.Log:
                        {
                            double x = stack[sp - 1];
                            stack[sp - 1] = _tables != null ? _tables.Log(x) : Math.Log(x);
                            break;
                        }

                    case OpCode.Min:
                        {
                            double b = stack[--sp];
                            double a = stack[--sp];
                            stack[sp++] = Math.Min(a, b);
                            break;
                        }
                    case OpCode.Max:
                        {
                            double b = stack[--sp];
                            double a = stack[--sp];
                            stack[sp++] = Math.Max(a, b);
                            break;
                        }
                    case OpCode.Clamp:
                        {
                            double hi = stack[--sp];
                            double lo = stack[--sp];
                            double x = stack[--sp];
                            if (x < lo) x = lo;
                            else if (x > hi) x = hi;
                            stack[sp++] = x;
                            break;
                        }

                    default:
                        throw new InvalidOperationException($"Unknown opcode:{ins.Op}");
                }
            }

            return sp > 0 ? stack[sp - 1] : 0.0;
        }

        private static int NextPow2(int x)
        {
            if (x <= 1) return 1;
            uint v = (uint)x;
            v--;
            v |= v >> 1;
            v |= v >> 2;
            v |= v >> 4;
            v |= v >> 8;
            v |= v >> 16;
            v++;
            int r = (int)v;
            return r < 1024 ? 1024 : r;
        }
    }

   
}
