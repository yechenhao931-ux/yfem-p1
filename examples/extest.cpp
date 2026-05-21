#include "mfem.hpp"
#include <fstream>
#include <iostream>
#include <cmath>

using namespace std;
using namespace mfem;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ===========================
// 解析解
// ===========================
double exact_solution(const Vector &x)
{
    return sin(M_PI * x(0)) *
           sin(M_PI * x(1)) *
           sin(M_PI * x(2));
}

// ===========================
// RHS
// -Δu = f
// ===========================
double rhs_function(const Vector &x)
{
    return 3.0 * M_PI * M_PI *
           sin(M_PI * x(0)) *
           sin(M_PI * x(1)) *
           sin(M_PI * x(2));
}

// ===========================
// Gradient of exact solution
// ===========================
void exact_grad(const Vector &x, Vector &grad)
{
    grad.SetSize(3);

    grad(0) =
        M_PI * cos(M_PI * x(0)) *
        sin(M_PI * x(1)) *
        sin(M_PI * x(2));

    grad(1) =
        M_PI * sin(M_PI * x(0)) *
        cos(M_PI * x(1)) *
        sin(M_PI * x(2));

    grad(2) =
        M_PI * sin(M_PI * x(0)) *
        sin(M_PI * x(1)) *
        cos(M_PI * x(2));
}

int main(int argc, char *argv[])
{
    // ===========================
    // 参数
    // ===========================
    int order = 1;
    int ref_levels = 5;

    OptionsParser args(argc, argv);

    args.AddOption(&order,
                   "-o",
                   "--order",
                   "Finite element order.");

    args.AddOption(&ref_levels,
                   "-r",
                   "--refine",
                   "Number of refinements.");

    args.Parse();

    if (!args.Good())
    {
        args.PrintUsage(cout);
        return 1;
    }

    args.PrintOptions(cout);

    cout << "\n====================================\n";
    cout << "3D Box Mesh Convergence Study\n";
    cout << "====================================\n";

    // ===========================
    // 收敛表头
    // ===========================
    cout << "\n";
    cout << "RefLevel"
         << "\t"
         << "NE"
         << "\t\t"
         << "L2 Error"
         << "\t\t"
         << "H1 Error"
         << endl;

    double prev_l2 = -1.0;
    double prev_h1 = -1.0;

    // ===========================
    // 多层加密循环
    // ===========================
    for (int ref = 0; ref < ref_levels; ref++)
    {
        // ===========================
        // 1. 生成三维长方体网格
        // ===========================
        int nx = 2 << ref;
        int ny = 2 << ref;
        int nz = 2 << ref;

        Mesh mesh =
            Mesh::MakeCartesian3D(
                nx,
                ny,
                nz,
                Element::HEXAHEDRON,
                1.0,
                1.0,
                1.0);

        int dim = mesh.Dimension();

        // ===========================
        // 2. FE Space
        // ===========================
        H1_FECollection fec(order, dim);

        FiniteElementSpace fespace(&mesh, &fec);

        // ===========================
        // 3. 边界条件
        // ===========================
        Array<int> ess_bdr(mesh.bdr_attributes.Max());

        ess_bdr = 1;

        Array<int> ess_tdof_list;

        fespace.GetEssentialTrueDofs(
            ess_bdr,
            ess_tdof_list);

        // ===========================
        // 4. RHS
        // ===========================
        FunctionCoefficient rhs_coeff(rhs_function);

        LinearForm b(&fespace);

        b.AddDomainIntegrator(
            new DomainLFIntegrator(rhs_coeff));

        b.Assemble();

        // ===========================
        // 5. 解向量
        // ===========================
        GridFunction x(&fespace);

        x = 0.0;

        // ===========================
        // 6. 双线性型
        // ===========================
        BilinearForm a(&fespace);

        ConstantCoefficient one(1.0);

        a.AddDomainIntegrator(
            new DiffusionIntegrator(one));

        a.Assemble();

        // ===========================
        // 7. 线性系统
        // ===========================
        SparseMatrix A;

        Vector B, X;

        a.FormLinearSystem(
            ess_tdof_list,
            x,
            b,
            A,
            X,
            B);

        // ===========================
        // 8. 求解
        // ===========================
        GSSmoother M(A);

        PCG(A,
            M,
            B,
            X,
            1,
            500,
            1e-12,
            0.0);

        // ===========================
        // 9. 恢复有限元解
        // ===========================
        a.RecoverFEMSolution(X, b, x);

        // ===========================
        // 10. 误差分析
        // ===========================
        FunctionCoefficient exact_coeff(exact_solution);

        VectorFunctionCoefficient grad_coeff(
            dim,
            exact_grad);

        double l2_error =
            x.ComputeL2Error(exact_coeff);

        double h1_error =
            x.ComputeH1Error(
                &exact_coeff,
                &grad_coeff);

        // ===========================
        // 输出
        // ===========================
        cout << ref
             << "\t\t"
             << mesh.GetNE()
             << "\t\t"
             << l2_error
             << "\t"
             << h1_error;

        // ===========================
        // 收敛阶
        // ===========================
        if (ref > 0)
        {
            double l2_rate =
                log(prev_l2 / l2_error) / log(2.0);

            double h1_rate =
                log(prev_h1 / h1_error) / log(2.0);

            cout << "\tL2 rate = "
                 << l2_rate
                 << "\tH1 rate = "
                 << h1_rate;
        }

        cout << endl;

        prev_l2 = l2_error;
        prev_h1 = h1_error;
    }

    return 0;
}