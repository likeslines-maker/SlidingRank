using System;
using System.Linq.Expressions;
using System.Reflection;
using System.Threading.Tasks;

namespace SlidingRank.FastCalc
{
    internal enum OpCodeN : byte
    {
        PushVar,// Arg = index (stored in InstrN.I)
        PushConst,// ArgD

        Add, Sub, Mul,
        AddConst, SubConst, MulConst,
        DivConstInv,

        Neg, Abs,
        Sin, Cos, Exp, Log,
        Min, Max, Clamp
    }

    internal readonly struct InstrN
    {
        public readonly OpCodeN Op;
        public readonly int I;
        public readonly double D;

        public InstrN(OpCodeN op, int i, double d) { Op = op; I = i; D = d; }
        public static InstrN V(OpCodeN op, int i) => new InstrN(op, i, 0);
        public static InstrN C(double d) => new InstrN(OpCodeN.PushConst, 0, d);
        public static InstrN K(OpCodeN op, double d) => new InstrN(op, 0, d);
        public static InstrN O(OpCodeN op) => new InstrN(op, 0, 0);
    }

    public sealed class FastCalcN
    {
        private readonly int _varCount;
        private readonly InstrN[] _code;
        private readonly FastMathTables? _tables;

        private readonly bool _cacheEnabled;
        private readonly QuantizerN? _q;
        private readonly QuantizedCache? _cache;

        private readonly Func<FastCalcN, double[], double>? _evalArrayIl;
        private readonly Func<FastCalcN, double[], int, double>? _evalFlatIl;

        private FastCalcN(
 int varCount,
 InstrN[] code,
 FastMathTables? tables,
 bool cacheEnabled,
 QuantizerN? q,
 QuantizedCache? cache,
 Func<FastCalcN, double[], double>? evalArrayIl,
 Func<FastCalcN, double[], int, double>? evalFlatIl)
        {
            _varCount = varCount;
            _code = code;
            _tables = tables;
            _cacheEnabled = cacheEnabled;
            _q = q;
            _cache = cache;
            _evalArrayIl = evalArrayIl;
            _evalFlatIl = evalFlatIl;
        }


        public static FastCalcN Compile(Expression<Func<double[], double>> expr, FastCalcNOptions options)
        {
            if (expr == null) throw new ArgumentNullException(nameof(expr));
            if (options == null) throw new ArgumentNullException(nameof(options));

            int varCount = InferVarCount(expr);
            options.Validate(varCount);

            var code = FastCalcNCompiler.Compile(expr, varCount);

            FastMathTables? tables = options.UseFastMathTables ? new FastMathTables(new FastCalcOptions
            {
                UseFastMathTables = true,
                TrigTableSize = options.TrigTableSize,
                ExpMin = options.ExpMin,
                ExpMax = options.ExpMax,
                ExpTableSize = options.ExpTableSize,
                LogMin = options.LogMin,
                LogMax = options.LogMax,
                LogTableSize = options.LogTableSize,
                EnableCache = false
            }) : null;

            Func<FastCalcN, double[], double>? evalArr = null;
            Func<FastCalcN, double[], int, double>? evalFlat = null;

            if (options.EnableIl)
            {
                try
                {
                    bool useTables = tables != null;
                    evalArr = FastCalcNIlCompiler.CompileArrayEvaluator(code, useTables);
                    evalFlat = FastCalcNIlCompiler.CompileFlatEvaluator(code, useTables, varCount);
                }
                catch
                {
                    // fallback to interpreter
                    evalArr = null;
                    evalFlat = null;
                }
            }


            bool cacheEnabled = false;
            QuantizerN? q = null;
            QuantizedCache? cache = null;

            if (options.EnableCache)
            {
                q = new QuantizerN(options.QuantBitsPerVar, options.Ranges!);

                // capacity under budget
                const int bytesPerEntry = 24;
                long maxEntries = options.CacheMaxBytes / bytesPerEntry;
                if (maxEntries < 1024) maxEntries = 1024;
                if (maxEntries > int.MaxValue) maxEntries = int.MaxValue;

                int cap = NextPow2((int)maxEntries);
                cache = new QuantizedCache(cap, options.CacheThreadSafe);
                cacheEnabled = true;
            }

            return new FastCalcN(varCount, code, tables, cacheEnabled, q, cache, evalArr, evalFlat);
        }

        public int VarCount => _varCount;

        public double Eval(ReadOnlySpan<double> vars)
        {
            if (vars.Length != _varCount) throw new ArgumentException("vars length mismatch");

            if (_cacheEnabled)
            {
                ulong key = _q!.Key(vars);
                if (_cache!.TryGet(key, out double v)) return v;
                double res = EvalCore(vars);
                _cache.Set(key, res);
                return res;
            }

            return EvalCore(vars);
        }

        public double Eval(double[] vars)
        {
            if (vars == null) throw new ArgumentNullException(nameof(vars));
            if (vars.Length != _varCount) throw new ArgumentException("vars length mismatch");

            if (_cacheEnabled)
            {
                ulong key = _q!.Key(vars);
                if (_cache!.TryGet(key, out double v)) return v;

                double res = (_evalArrayIl != null) ? _evalArrayIl(this, vars) : EvalCore(vars);
                _cache.Set(key, res);
                return res;
            }

            return (_evalArrayIl != null) ? _evalArrayIl(this, vars) : EvalCore(vars);
        }


        /// <summary>
        /// Batch eval for flat matrix varsFlat[rows*varCount] -> dst[rows]
        /// </summary>
        public void EvalBatchFlat(
 double[] varsFlat,
 int rows,
 int varCount,
 double[] dst,
 bool parallel,
 int maxDegreeOfParallelism)
        {
            if (varsFlat == null) throw new ArgumentNullException(nameof(varsFlat));
            if (dst == null) throw new ArgumentNullException(nameof(dst));

            if (varCount != _varCount) throw new ArgumentException("varCount mismatch");
            if (rows < 0) throw new ArgumentOutOfRangeException(nameof(rows));
            if (varsFlat.Length < rows * varCount) throw new ArgumentException("varsFlat too small");
            if (dst.Length < rows) throw new ArgumentException("dst too small");

            if (!parallel || rows == 0)
            {
                for (int r = 0; r < rows; r++)
                {
                    int baseIdx = r * varCount;
                    dst[r] = EvalFromFlatArray(varsFlat, baseIdx);
                }
                return;
            }
            var po = new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, maxDegreeOfParallelism) };

            Parallel.For(0, rows, po, r =>
            {
                int baseIdx = r * varCount;
                dst[r] = EvalFromFlatArray(varsFlat, baseIdx);
            });
        }

        public void EvalBatchFlat(
 ReadOnlySpan<double> varsFlat,
 int rows,
 int varCount,
 Span<double> dst)
        {
            if (varCount != _varCount) throw new ArgumentException("varCount mismatch");
            if (rows < 0) throw new ArgumentOutOfRangeException(nameof(rows));
            if (varsFlat.Length < rows * varCount) throw new ArgumentException("varsFlat too small");
            if (dst.Length < rows) throw new ArgumentException("dst too small");

            // single-thread only (Span нельзя в Parallel.For)
            for (int r = 0; r < rows; r++)
            {
                int baseIdx = r * varCount;
                dst[r] = EvalCoreFlat(varsFlat, baseIdx);
            }
        }

        private double EvalFromFlatArray(double[] flat, int baseIdx)
        {
            if (_cacheEnabled)
            {
                ulong key = _q!.KeyFromFlat(flat, baseIdx);
                if (_cache!.TryGet(key, out double v)) return v;

                double res = (_evalFlatIl != null) ? _evalFlatIl(this, flat, baseIdx) : EvalCoreFlat(flat, baseIdx);
                _cache.Set(key, res);
                return res;
            }

            return (_evalFlatIl != null) ? _evalFlatIl(this, flat, baseIdx) : EvalCoreFlat(flat, baseIdx);
        }
        private double EvalFromFlat(ReadOnlySpan<double> flat, int baseIdx)
        {
            if (_cacheEnabled)
            {
                ulong key = _q!.KeyFromFlat(flat, baseIdx);
                if (_cache!.TryGet(key, out double v)) return v;

                double res = EvalCoreFlat(flat, baseIdx);
                _cache.Set(key, res);
                return res;
            }

            return EvalCoreFlat(flat, baseIdx);
        }

        private double EvalCore(ReadOnlySpan<double> vars)
        {
            Span<double> stack = _code.Length <= 256 ? stackalloc double[_code.Length] : new double[_code.Length];
            int sp = 0;

            for (int ip = 0; ip < _code.Length; ip++)
            {
                var ins = _code[ip];
                switch (ins.Op)
                {
                    case OpCodeN.PushVar: stack[sp++] = vars[ins.I]; break;
                    case OpCodeN.PushConst: stack[sp++] = ins.D; break;

                    case OpCodeN.Add: { double b = stack[--sp]; double a = stack[--sp]; stack[sp++] = a + b; break; }
                    case OpCodeN.Sub: { double b = stack[--sp]; double a = stack[--sp]; stack[sp++] = a - b; break; }
                    case OpCodeN.Mul: { double b = stack[--sp]; double a = stack[--sp]; stack[sp++] = a * b; break; }

                    case OpCodeN.AddConst: stack[sp - 1] += ins.D; break;
                    case OpCodeN.SubConst: stack[sp - 1] -= ins.D; break;
                    case OpCodeN.MulConst: stack[sp - 1] *= ins.D; break;
                    case OpCodeN.DivConstInv: stack[sp - 1] *= ins.D; break;

                    case OpCodeN.Neg: stack[sp - 1] = -stack[sp - 1]; break;
                    case OpCodeN.Abs: stack[sp - 1] = Math.Abs(stack[sp - 1]); break;

                    case OpCodeN.Sin: stack[sp - 1] = _tables != null ? _tables.Sin(stack[sp - 1]) : Math.Sin(stack[sp - 1]); break;
                    case OpCodeN.Cos: stack[sp - 1] = _tables != null ? _tables.Cos(stack[sp - 1]) : Math.Cos(stack[sp - 1]); break;
                    case OpCodeN.Exp: stack[sp - 1] = _tables != null ? _tables.Exp(stack[sp - 1]) : Math.Exp(stack[sp - 1]); break;
                    case OpCodeN.Log: stack[sp - 1] = _tables != null ? _tables.Log(stack[sp - 1]) : Math.Log(stack[sp - 1]); break;

                    case OpCodeN.Min: { double b = stack[--sp]; double a = stack[--sp]; stack[sp++] = Math.Min(a, b); break; }
                    case OpCodeN.Max: { double b = stack[--sp]; double a = stack[--sp]; stack[sp++] = Math.Max(a, b); break; }
                    case OpCodeN.Clamp:
                        {
                            double hi = stack[--sp];
                            double lo = stack[--sp];
                            double x = stack[--sp];
                            if (x < lo) x = lo; else if (x > hi) x = hi;
                            stack[sp++] = x;
                            break;
                        }

                    default: throw new InvalidOperationException($"Unknown opcode:{ins.Op}");
                }
            }

            return sp > 0 ? stack[sp - 1] : 0.0;
        }

        private double EvalCoreFlat(ReadOnlySpan<double> flat, int baseIdx)
        {
            Span<double> stack = _code.Length <= 256 ? stackalloc double[_code.Length] : new double[_code.Length];
            int sp = 0;

            for (int ip = 0; ip < _code.Length; ip++)
            {
                var ins = _code[ip];
                switch (ins.Op)
                {
                    case OpCodeN.PushVar: stack[sp++] = flat[baseIdx + ins.I]; break;
                    case OpCodeN.PushConst: stack[sp++] = ins.D; break;

                    case OpCodeN.Add: { double b = stack[--sp]; double a = stack[--sp]; stack[sp++] = a + b; break; }
                    case OpCodeN.Sub: { double b = stack[--sp]; double a = stack[--sp]; stack[sp++] = a - b; break; }
                    case OpCodeN.Mul: { double b = stack[--sp]; double a = stack[--sp]; stack[sp++] = a * b; break; }

                    case OpCodeN.AddConst: stack[sp - 1] += ins.D; break;
                    case OpCodeN.SubConst: stack[sp - 1] -= ins.D; break;
                    case OpCodeN.MulConst: stack[sp - 1] *= ins.D; break;
                    case OpCodeN.DivConstInv: stack[sp - 1] *= ins.D; break;

                    case OpCodeN.Neg: stack[sp - 1] = -stack[sp - 1]; break;
                    case OpCodeN.Abs: stack[sp - 1] = Math.Abs(stack[sp - 1]); break;

                    case OpCodeN.Sin: stack[sp - 1] = _tables != null ? _tables.Sin(stack[sp - 1]) : Math.Sin(stack[sp - 1]); break;
                    case OpCodeN.Cos: stack[sp - 1] = _tables != null ? _tables.Cos(stack[sp - 1]) : Math.Cos(stack[sp - 1]); break;
                    case OpCodeN.Exp: stack[sp - 1] = _tables != null ? _tables.Exp(stack[sp - 1]) : Math.Exp(stack[sp - 1]); break;
                    case OpCodeN.Log: stack[sp - 1] = _tables != null ? _tables.Log(stack[sp - 1]) : Math.Log(stack[sp - 1]); break;

                    case OpCodeN.Min: { double b = stack[--sp]; double a = stack[--sp]; stack[sp++] = Math.Min(a, b); break; }
                    case OpCodeN.Max: { double b = stack[--sp]; double a = stack[--sp]; stack[sp++] = Math.Max(a, b); break; }
                    case OpCodeN.Clamp:
                        {
                            double hi = stack[--sp];
                            double lo = stack[--sp];
                            double x = stack[--sp];
                            if (x < lo) x = lo; else if (x > hi) x = hi;
                            stack[sp++] = x;
                            break;
                        }

                    default: throw new InvalidOperationException($"Unknown opcode:{ins.Op}");
                }
            }

            return sp > 0 ? stack[sp - 1] : 0.0;
        }

        private static int InferVarCount(System.Linq.Expressions.Expression<System.Func<double[], double>> expr)
        {
            int max = -1;

            void Walk(System.Linq.Expressions.Expression e)
            {
                if (e is System.Linq.Expressions.BinaryExpression b)
                {
                    // ArrayIndex может приходить как BinaryExpression
                    if (b.NodeType == System.Linq.Expressions.ExpressionType.ArrayIndex)
                    {
                        // left must be parameter x,right must be const index
                        if (b.Left is System.Linq.Expressions.ParameterExpression &&
                        b.Right is System.Linq.Expressions.ConstantExpression ce)
                        {
                            int idx = Convert.ToInt32(ce.Value);
                            if (idx > max) max = idx;
                            return;
                        }
                        throw new NotSupportedException("Only x[constIndex] is supported for variables.");
                    }

                    Walk(b.Left);
                    Walk(b.Right);
                    return;
                }

                if (e is System.Linq.Expressions.UnaryExpression u)
                {
                    Walk(u.Operand);
                    return;
                }

                if (e is System.Linq.Expressions.MethodCallExpression c)
                {
                    foreach (var a in c.Arguments) Walk(a);
                    return;
                }

                if (e is System.Linq.Expressions.IndexExpression ix)
                {
                    // x[const]
                    if (ix.Object is System.Linq.Expressions.ParameterExpression &&
                    ix.Arguments.Count == 1 &&
                    ix.Arguments[0] is System.Linq.Expressions.ConstantExpression ce)
                    {
                        int idx = Convert.ToInt32(ce.Value);
                        if (idx > max) max = idx;
                        return;
                    }
                    throw new NotSupportedException("Only x[constIndex] is supported for variables.");
                }

                if (e is System.Linq.Expressions.ConstantExpression) return;
                if (e is System.Linq.Expressions.ParameterExpression) return;

                throw new NotSupportedException($"Unsupported expression node:{e.NodeType}");
            }

            Walk(expr.Body);

            if (max < 0)
                throw new ArgumentException("No variables used (x[i]) in expression.");

            return max + 1;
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

        private static bool TryGetArray(ReadOnlySpan<double> span, out double[]? arr)
        {
            // no safe universal way; return false and caller will copy
            arr = null;
            return false;
        }
    }

    internal static class FastCalcNCompiler
    {
        private static readonly MethodInfo M_Sin1 = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Sin))!;
        private static readonly MethodInfo M_Cos1 = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Cos))!;
        private static readonly MethodInfo M_Exp1 = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Exp))!;
        private static readonly MethodInfo M_Log1 = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Log))!;
        private static readonly MethodInfo M_Abs1 = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Abs))!;
        private static readonly MethodInfo M_Min1 = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Min))!;
        private static readonly MethodInfo M_Max1 = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Max))!;
        private static readonly MethodInfo M_Clamp1 = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Clamp))!;

        public static InstrN[] Compile(Expression<Func<double[], double>> expr, int varCount)
        {
            var list = new List<InstrN>(128);
            Emit(expr.Body, list);
            return list.ToArray();
        }

        private static void Emit(Expression e, List<InstrN> outInstr)
        {
            switch (e.NodeType)
            {
                case ExpressionType.Add:
                    {
                        var b = (BinaryExpression)e;
                        if (TryConst(b.Right, out double c))
                        { Emit(b.Left, outInstr); outInstr.Add(InstrN.K(OpCodeN.AddConst, c)); return; }
                        if (TryConst(b.Left, out c))
                        { Emit(b.Right, outInstr); outInstr.Add(InstrN.K(OpCodeN.AddConst, c)); return; }
                        Emit(b.Left, outInstr); Emit(b.Right, outInstr); outInstr.Add(InstrN.O(OpCodeN.Add)); return;
                    }

                case ExpressionType.Subtract:
                    {
                        var b = (BinaryExpression)e;
                        if (TryConst(b.Right, out double c))
                        { Emit(b.Left, outInstr); outInstr.Add(InstrN.K(OpCodeN.SubConst, c)); return; }
                        Emit(b.Left, outInstr); Emit(b.Right, outInstr); outInstr.Add(InstrN.O(OpCodeN.Sub)); return;
                    }

                case ExpressionType.Multiply:
                    {
                        var b = (BinaryExpression)e;
                        if (TryConst(b.Right, out double c))
                        { Emit(b.Left, outInstr); outInstr.Add(InstrN.K(OpCodeN.MulConst, c)); return; }
                        if (TryConst(b.Left, out c))
                        { Emit(b.Right, outInstr); outInstr.Add(InstrN.K(OpCodeN.MulConst, c)); return; }
                        Emit(b.Left, outInstr); Emit(b.Right, outInstr); outInstr.Add(InstrN.O(OpCodeN.Mul)); return;
                    }

                case ExpressionType.Divide:
                    {
                        var b = (BinaryExpression)e;
                        if (!TryConst(b.Right, out double d))
                            throw new NotSupportedException("Only division by constant is supported (/const).");
                        if (d == 0) throw new DivideByZeroException();
                        Emit(b.Left, outInstr);
                        outInstr.Add(InstrN.K(OpCodeN.DivConstInv, 1.0 / d));
                        return;
                    }

                case ExpressionType.Negate:
                    {
                        var u = (UnaryExpression)e;
                        Emit(u.Operand, outInstr);
                        outInstr.Add(InstrN.O(OpCodeN.Neg));
                        return;
                    }

                case ExpressionType.Constant:
                    {
                        double v = Convert.ToDouble(((ConstantExpression)e).Value);
                        outInstr.Add(InstrN.C(v));
                        return;
                    }

                // ---- variable access:x[const] ----
                case ExpressionType.Index:
                    {
                        // IndexExpression
                        if (!TryEmitArrayIndex((IndexExpression)e, out int idx))
                            throw new NotSupportedException("Only x[constIndex] is supported.");
                        outInstr.Add(InstrN.V(OpCodeN.PushVar, idx));
                        return;
                    }

                case ExpressionType.ArrayIndex:
                    {
                        // BinaryExpression:ArrayIndex(x,const)
                        if (!TryEmitArrayIndex((BinaryExpression)e, out int idx))
                            throw new NotSupportedException("Only x[constIndex] is supported.");
                        outInstr.Add(InstrN.V(OpCodeN.PushVar, idx));
                        return;
                    }

                case ExpressionType.Call:
                    {
                        var c = (MethodCallExpression)e;
                        var mi = c.Method;

                        if (mi == M_Sin1) { Emit(c.Arguments[0], outInstr); outInstr.Add(InstrN.O(OpCodeN.Sin)); return; }
                        if (mi == M_Cos1) { Emit(c.Arguments[0], outInstr); outInstr.Add(InstrN.O(OpCodeN.Cos)); return; }
                        if (mi == M_Exp1) { Emit(c.Arguments[0], outInstr); outInstr.Add(InstrN.O(OpCodeN.Exp)); return; }
                        if (mi == M_Log1) { Emit(c.Arguments[0], outInstr); outInstr.Add(InstrN.O(OpCodeN.Log)); return; }

                        if (mi == M_Abs1) { Emit(c.Arguments[0], outInstr); outInstr.Add(InstrN.O(OpCodeN.Abs)); return; }
                        if (mi == M_Min1) { Emit(c.Arguments[0], outInstr); Emit(c.Arguments[1], outInstr); outInstr.Add(InstrN.O(OpCodeN.Min)); return; }
                        if (mi == M_Max1) { Emit(c.Arguments[0], outInstr); Emit(c.Arguments[1], outInstr); outInstr.Add(InstrN.O(OpCodeN.Max)); return; }
                        if (mi == M_Clamp1) { Emit(c.Arguments[0], outInstr); Emit(c.Arguments[1], outInstr); Emit(c.Arguments[2], outInstr); outInstr.Add(InstrN.O(OpCodeN.Clamp)); return; }

                        throw new NotSupportedException($"Unsupported call:{mi.DeclaringType?.Name}.{mi.Name}");
                    }

                default:
                    throw new NotSupportedException($"Unsupported node:{e.NodeType}");
            }
        }

        private static bool TryEmitArrayIndex(IndexExpression ix, out int idx)
        {
            idx = 0;
            if (ix.Object is not ParameterExpression) return false;
            if (ix.Arguments.Count != 1) return false;
            if (ix.Arguments[0] is not ConstantExpression ce) return false;

            idx = Convert.ToInt32(ce.Value);
            return idx >= 0;
        }

        private static bool TryEmitArrayIndex(BinaryExpression b, out int idx)
        {
            idx = 0;
            // left:array,right:index
            if (b.Left is not ParameterExpression) return false;
            if (b.Right is not ConstantExpression ce) return false;

            idx = Convert.ToInt32(ce.Value);
            return idx >= 0;
        }

        private static bool TryConst(Expression e, out double v)
        {
            if (e is ConstantExpression ce)
            {
                v = Convert.ToDouble(ce.Value);
                return true;
            }
            v = 0;
            return false;
        }
    }

}
