using System;
using System.Collections.Generic;
using System.Linq.Expressions;
using System.Reflection;

namespace SlidingRank.FastCalc
{
    internal enum OpCode : byte
    {
        PushVarF,
        PushVarR,
        PushVarT,
        PushVarEr,

        PushConst,

        Add,
        Sub,
        Mul,

        MulConst,
        AddConst,
        SubConst,

        DivConstInv,// multiply by precomputed 1/const

        Neg,
        Abs,

        Sin,
        Cos,
        Exp,
        Log,

        Min,
        Max,
        Clamp
    }

    internal readonly record struct Instr(OpCode Op, double Arg);

    internal static class FastCalcCompiler
    {
        private static readonly MethodInfo M_Sin = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Sin))!;
        private static readonly MethodInfo M_Cos = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Cos))!;
        private static readonly MethodInfo M_Exp = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Exp))!;
        private static readonly MethodInfo M_Log = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Log))!;
        private static readonly MethodInfo M_Abs = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Abs))!;
        private static readonly MethodInfo M_Min = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Min))!;
        private static readonly MethodInfo M_Max = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Max))!;
        private static readonly MethodInfo M_Clamp = typeof(FastCalcMath).GetMethod(nameof(FastCalcMath.Clamp))!;

        public static Instr[] Compile(Expression<Func<Vars4, double>> expr)
        {
            if (expr == null) throw new ArgumentNullException(nameof(expr));
            var list = new List<Instr>(128);
            Emit(expr.Body, list);
            return list.ToArray();
        }

        private static void Emit(Expression e, List<Instr> outInstr)
        {
            switch (e.NodeType)
            {
                case ExpressionType.Add:
                    {
                        var b = (BinaryExpression)e;
                        // const folding for one side
                        if (TryConst(b.Right, out double c))
                        {
                            Emit(b.Left, outInstr);
                            outInstr.Add(new Instr(OpCode.AddConst, c));
                            return;
                        }
                        if (TryConst(b.Left, out c))
                        {
                            Emit(b.Right, outInstr);
                            outInstr.Add(new Instr(OpCode.AddConst, c));
                            return;
                        }

                        Emit(b.Left, outInstr);
                        Emit(b.Right, outInstr);
                        outInstr.Add(new Instr(OpCode.Add, 0));
                        return;
                    }

                case ExpressionType.Subtract:
                    {
                        var b = (BinaryExpression)e;

                        if (TryConst(b.Right, out double c))
                        {
                            Emit(b.Left, outInstr);
                            outInstr.Add(new Instr(OpCode.SubConst, c));
                            return;
                        }

                        Emit(b.Left, outInstr);
                        Emit(b.Right, outInstr);
                        outInstr.Add(new Instr(OpCode.Sub, 0));
                        return;
                    }

                case ExpressionType.Multiply:
                    {
                        var b = (BinaryExpression)e;
                        if (TryConst(b.Right, out double c))
                        {
                            Emit(b.Left, outInstr);
                            outInstr.Add(new Instr(OpCode.MulConst, c));
                            return;
                        }
                        if (TryConst(b.Left, out c))
                        {
                            Emit(b.Right, outInstr);
                            outInstr.Add(new Instr(OpCode.MulConst, c));
                            return;
                        }
                        Emit(b.Left, outInstr);
                        Emit(b.Right, outInstr);
                        outInstr.Add(new Instr(OpCode.Mul, 0));
                        return;
                    }

                case ExpressionType.Divide:
                    {
                        var b = (BinaryExpression)e;
                        // only /const supported
                        if (!TryConst(b.Right, out double d))
                            throw new NotSupportedException("Only division by constant is supported (/const).");

                        if (d == 0) throw new DivideByZeroException();
                        Emit(b.Left, outInstr);
                        outInstr.Add(new Instr(OpCode.DivConstInv, 1.0 / d));
                        return;
                    }

                case ExpressionType.Negate:
                    {
                        var u = (UnaryExpression)e;
                        Emit(u.Operand, outInstr);
                        outInstr.Add(new Instr(OpCode.Neg, 0));
                        return;
                    }

                case ExpressionType.Constant:
                    {
                        double v = Convert.ToDouble(((ConstantExpression)e).Value);
                        outInstr.Add(new Instr(OpCode.PushConst, v));
                        return;
                    }

                case ExpressionType.MemberAccess:
                    {
                        // Vars4 property access
                        var m = (MemberExpression)e;
                        if (m.Expression is not ParameterExpression)
                            throw new NotSupportedException("Only Vars4 members are supported.");

                        if (m.Member.Name == nameof(Vars4.F)) { outInstr.Add(new Instr(OpCode.PushVarF, 0)); return; }
                        if (m.Member.Name == nameof(Vars4.R)) { outInstr.Add(new Instr(OpCode.PushVarR, 0)); return; }
                        if (m.Member.Name == nameof(Vars4.T)) { outInstr.Add(new Instr(OpCode.PushVarT, 0)); return; }
                        if (m.Member.Name == nameof(Vars4.Er)) { outInstr.Add(new Instr(OpCode.PushVarEr, 0)); return; }

                        throw new NotSupportedException($"Unknown Vars4 member:{m.Member.Name}");
                    }

                case ExpressionType.Call:
                    {
                        var c = (MethodCallExpression)e;
                        var mi = c.Method;

                        if (mi == M_Sin) { Emit(c.Arguments[0], outInstr); outInstr.Add(new Instr(OpCode.Sin, 0)); return; }
                        if (mi == M_Cos) { Emit(c.Arguments[0], outInstr); outInstr.Add(new Instr(OpCode.Cos, 0)); return; }
                        if (mi == M_Exp) { Emit(c.Arguments[0], outInstr); outInstr.Add(new Instr(OpCode.Exp, 0)); return; }
                        if (mi == M_Log) { Emit(c.Arguments[0], outInstr); outInstr.Add(new Instr(OpCode.Log, 0)); return; }

                        if (mi == M_Abs) { Emit(c.Arguments[0], outInstr); outInstr.Add(new Instr(OpCode.Abs, 0)); return; }
                        if (mi == M_Min) { Emit(c.Arguments[0], outInstr); Emit(c.Arguments[1], outInstr); outInstr.Add(new Instr(OpCode.Min, 0)); return; }
                        if (mi == M_Max) { Emit(c.Arguments[0], outInstr); Emit(c.Arguments[1], outInstr); outInstr.Add(new Instr(OpCode.Max, 0)); return; }
                        if (mi == M_Clamp)
                        {
                            Emit(c.Arguments[0], outInstr);
                            Emit(c.Arguments[1], outInstr);
                            Emit(c.Arguments[2], outInstr);
                            outInstr.Add(new Instr(OpCode.Clamp, 0));
                            return;
                        }

                        throw new NotSupportedException($"Unsupported method call:{mi.DeclaringType?.Name}.{mi.Name}");
                    }

                default:
                    throw new NotSupportedException($"Unsupported node:{e.NodeType}");
            }
        }

        private static bool TryConst(Expression e, out double value)
        {
            if (e is ConstantExpression ce)
            {
                value = Convert.ToDouble(ce.Value);
                return true;
            }
            value = 0;
            return false;
        }
    }
}
