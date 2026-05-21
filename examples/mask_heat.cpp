//                MFEM-based multi-material mask thermal baseline
//
// Derived from MFEM Example 16 (ex16p.cpp). Drop into mfem/examples/ and
// build with the same Makefile rule pattern as ex16p:
//
//     make mask_heat MFEM_USE_CUDA=YES
//
// Physics
// -------
//   rho_cp(x) * dT/dt = div( k(x, T) * grad T ) + Q(x, t)
//
//   * Three materials assigned by element attribute:
//       1 = absorber (TaN-like, top thin layer)
//       2 = multilayer (effective Mo/Si stack)
//       3 = substrate (LTEM / quartz)
//   * k(T) is a per-material quadratic polynomial in (T - T_ref).
//   * Q is a Gaussian-in-(x,y), pulsed-in-time source deposited ONLY in
//     the absorber attribute, mimicking EUV absorption.
//
// What this file is for
// ---------------------
//   A clean, profile-ready baseline for thesis work on accelerating
//   MFEM's variable-coefficient PA Diffusion + Mass kernels in the
//   context of mask thermal simulation.
//
//   The code intentionally does *not* try to be fast. It exposes:
//     * Assembly level switch (FA / PA)             -fa / -pa
//     * Device switch (cpu / cuda)                  -d cpu / -d cuda
//     * Per-phase wall-clock timers
//     * Per-time-step CG iteration counts
//     * Final CSV row summary on stdout
//   so you can locate the actual hot spots before optimizing.
//
// Profile-friendly runs
// ---------------------
//   CPU baseline:
//     ./mask_heat -fa -d cpu  -nx 32 -ny 32 -nz 16 -o 3 -nsteps 50
//   GPU PA:
//     ./mask_heat -pa -d cuda -nx 64 -ny 64 -nz 24 -o 3 -nsteps 50
//
//   Nsight Systems (wall-clock timeline of one run):
//     nsys profile --stats=true -o mask_heat_pa \
//          ./mask_heat -pa -d cuda -nsteps 20
//
//   Nsight Compute (deep kernel metrics on a few steps):
//     ncu --set full --launch-skip 50 --launch-count 5 \
//         ./mask_heat -pa -d cuda -nsteps 60
//
// NOTE: Requires MFEM built with MPI + HYPRE (and CUDA if running -d cuda).
//       Run single-rank for now: mpirun -np 1 ./mask_heat ...

#include "mfem.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>

using namespace std;
using namespace mfem;

// ===========================================================================
//  Physical / geometric parameters (override via CLI where it matters)
// ===========================================================================

// All lengths in micrometers, time in microseconds, T in Kelvin.
// k in W/(m K), rho_cp in J/(m^3 K). The units don't have to be SI-consistent
// for benchmarking — they just need to give a well-conditioned problem.

constexpr double T_REF = 300.0;            // K (initial uniform temperature)

constexpr double Z_TOTAL          = 5.0;   // total slab thickness  [um]
constexpr double Z_ML_TOP         = 0.5;   // distance from top to ML top
constexpr double Z_ML_THICKNESS   = 0.3;   // multilayer thickness

// Per-material properties.  k(T) = k0 + k1*(T-T_REF) + k2*(T-T_REF)^2
struct MatProp
{
   double rho_cp;
   double k0, k1, k2;
};
// Indexed by (attribute - 1)
static const MatProp MATERIALS[3] =
{
   //  rho_cp        k0       k1         k2
   {   2.5e6,       18.0,    1.0e-3,    0.0     },   // 1: absorber (TaN-like)
   {   2.0e6,        5.0,    5.0e-4,    0.0     },   // 2: multilayer effective
   {   1.6e6,        1.4,   -2.0e-4,    0.0     }    // 3: substrate (LTEM)
};

// EUV-like source defaults
struct SourceParams
{
   double x0 = 5.0, y0 = 5.0;        // beam center, in mesh units (um)
   double sigma = 1.5;               // beam std dev
   double power_peak = 5.0e10;       // W/m^3 peak in absorber
   double pulse_freq_us = 0.05;      // 50 kHz = 0.05 /us
   double pulse_duty = 0.10;
};

// ===========================================================================
//  Coefficients
// ===========================================================================

// rho_cp(x): piecewise constant by attribute
class RhoCpCoeff : public Coefficient
{
public:
   double Eval(ElementTransformation &Tr, const IntegrationPoint &) override
   {
      const int a = Tr.Attribute;
      const int m = (a >= 1 && a <= 3) ? a - 1 : 0;
      return MATERIALS[m].rho_cp;
   }
};

// k(x, T) using a GridFunction snapshot of T for the (frozen) nonlinearity.
// This is the same Picard-style linearization that ex16p uses.
class MaterialKCoeff : public Coefficient
{
   const ParGridFunction *T_gf;
public:
   explicit MaterialKCoeff(const ParGridFunction *T) : T_gf(T) {}

   double Eval(ElementTransformation &Tr, const IntegrationPoint &ip) override
   {
      const int a = Tr.Attribute;
      const int m = (a >= 1 && a <= 3) ? a - 1 : 0;
      const MatProp &mat = MATERIALS[m];
      const double T = T_gf->GetValue(Tr, ip);
      const double dT = T - T_REF;
      return mat.k0 + mat.k1 * dT + mat.k2 * dT * dT;
   }
};

// EUV-like source: Gaussian-in-xy, pulsed-in-time, restricted to absorber.
class EUVSourceCoeff : public Coefficient
{
   SourceParams p;
   double t = 0.0;
public:
   explicit EUVSourceCoeff(const SourceParams &p_) : p(p_) {}

   void SetTime(double t_) override { t = t_; }

   double Eval(ElementTransformation &Tr, const IntegrationPoint &ip) override
   {
      if (Tr.Attribute != 1) { return 0.0; }
      double xyz[3];
      Vector tip(xyz, 3);
      Tr.Transform(ip, tip);
      const double dx = xyz[0] - p.x0;
      const double dy = xyz[1] - p.y0;
      const double spatial = std::exp(-(dx*dx + dy*dy) /
                                      (2.0 * p.sigma * p.sigma));
      const double phase = std::fmod(t * p.pulse_freq_us, 1.0);
      const double temporal = (phase >= 0.0 && phase < p.pulse_duty) ? 1.0
                                                                     : 0.0;
      return p.power_peak * spatial * temporal;
   }
};

// ===========================================================================
//  Lightweight composite operator T = M + dt * K  (works for PA and FA)
// ===========================================================================
class TOperator : public Operator
{
   const Operator *Mop_;
   const Operator *Kop_;
   double dt_;
   mutable Vector z_;
public:
   TOperator(const Operator *Mop, const Operator *Kop, double dt)
      : Operator(Mop->Height()), Mop_(Mop), Kop_(Kop), dt_(dt),
        z_(Mop->Height()) { z_.UseDevice(true); }

   void Mult(const Vector &x, Vector &y) const override
   {
      Mop_->Mult(x, y);
      Kop_->Mult(x, z_);
      y.Add(dt_, z_);
   }
};

// ===========================================================================
//  Conduction operator (with source) and PA/FA support
// ===========================================================================
class MaskConductionOperator : public TimeDependentOperator
{
protected:
   ParFiniteElementSpace &fespace;
   AssemblyLevel asm_level;
   Array<int> ess_tdof_list;            // empty (insulating BC)

   ParBilinearForm *M = nullptr;
   ParBilinearForm *K = nullptr;
   ParLinearForm   *b_form = nullptr;

   OperatorHandle Mop, Kop;
   unique_ptr<TOperator> T_oper;
   double current_dt = 0.0;

   // Solvers
   CGSolver M_solver;
   unique_ptr<Solver> M_prec;
   CGSolver T_solver;
   unique_ptr<Solver> T_prec;

   // Coefficients and state
   ParGridFunction T_gf;
   MaterialKCoeff k_coeff;
   RhoCpCoeff     rho_cp_coeff;
   EUVSourceCoeff *source_coeff;        // owned externally
   Vector b_vec;                        // RHS source in T-vector form

   mutable Vector z;

public:
   // Profiling
   StopWatch sw_setparams;
   StopWatch sw_assemble_src;
   StopWatch sw_form_T;
   StopWatch sw_solve;
   long long total_cg_iters = 0;
   int n_solves = 0;

   MaskConductionOperator(ParFiniteElementSpace &fes,
                          AssemblyLevel level,
                          EUVSourceCoeff *src,
                          const Vector &u_init);

   void Mult(const Vector &u, Vector &du_dt) const override;
   void ImplicitSolve(const double dt, const Vector &u, Vector &k) override;

   // Refresh K (because k(T) changed) and source RHS (because t changed).
   void SetParameters(const Vector &u, double t);

   ~MaskConductionOperator() override;
};

// ===========================================================================
//  Build a Cartesian hex mesh and assign material attributes by z-position.
//  z=0 is the bottom of the substrate, z=Z_TOTAL is the absorber top.
// ===========================================================================
Mesh BuildMaskMesh(int nx, int ny, int nz, double Lx, double Ly, double Lz)
{
   Mesh mesh = Mesh::MakeCartesian3D(nx, ny, nz, Element::HEXAHEDRON,
                                     Lx, Ly, Lz, false);
   const double z_absorber_bottom = Lz - Z_ML_TOP;
   const double z_ml_bottom       = z_absorber_bottom - Z_ML_THICKNESS;
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      Vector center;
      mesh.GetElementCenter(e, center);
      const double zc = center(2);
      int attr;
      if      (zc >= z_absorber_bottom) { attr = 1; }   // absorber
      else if (zc >= z_ml_bottom)       { attr = 2; }   // multilayer
      else                              { attr = 3; }   // substrate
      mesh.SetAttribute(e, attr);
   }
   mesh.SetAttributes();
   return mesh;
}

// ===========================================================================
//  main
// ===========================================================================
int main(int argc, char *argv[])
{
   // --- 1. MPI / HYPRE init -----------------------------------------------
   Mpi::Init(argc, argv);
   const int myid = Mpi::WorldRank();
   Hypre::Init();

   // --- 2. CLI options ----------------------------------------------------
   int  nx = 32, ny = 32, nz = 16;
   double Lx = 10.0, Ly = 10.0, Lz = Z_TOTAL;
   int  order = 3;
   int  nsteps = 100;
   double dt = 1.0e-1;             // microseconds
   bool use_pa = false;
   const char *device_str = "cpu";
   bool csv = false;
   int  print_level = 0;
   double rel_tol = 1e-8;
   int  max_cg_iter = 200;

   OptionsParser args(argc, argv);
   args.AddOption(&nx, "-nx", "--nx", "Cells in x.");
   args.AddOption(&ny, "-ny", "--ny", "Cells in y.");
   args.AddOption(&nz, "-nz", "--nz", "Cells in z (full slab).");
   args.AddOption(&Lx, "-Lx", "--Lx", "Domain extent in x [um].");
   args.AddOption(&Ly, "-Ly", "--Ly", "Domain extent in y [um].");
   args.AddOption(&Lz, "-Lz", "--Lz", "Domain extent in z [um].");
   args.AddOption(&order, "-o", "--order", "Polynomial order.");
   args.AddOption(&nsteps, "-nsteps", "--nsteps", "Number of time steps.");
   args.AddOption(&dt, "-dt", "--dt", "Time step [us].");
   args.AddOption(&use_pa, "-pa", "--partial-assembly", "-fa",
                  "--full-assembly", "Use partial assembly.");
   args.AddOption(&device_str, "-d", "--device", "Device: cpu | cuda | ...");
   args.AddOption(&csv, "-csv", "--csv", "-no-csv", "--no-csv",
                  "Print a single CSV summary row at end.");
   args.AddOption(&print_level, "-pl", "--print-level",
                  "Solver verbosity (0=quiet).");
   args.AddOption(&rel_tol, "-rtol", "--rel-tol", "CG relative tolerance.");
   args.AddOption(&max_cg_iter, "-mci", "--max-cg-iter",
                  "CG max iterations per solve.");
   args.Parse();
   if (!args.Good())
   {
      if (myid == 0) { args.PrintUsage(cout); }
      return 1;
   }
   if (myid == 0 && !csv) { args.PrintOptions(cout); }

   // --- 3. Device ----------------------------------------------------------
   Device device(device_str);
   if (myid == 0 && !csv) { device.Print(); }

   // --- 4. Mesh ------------------------------------------------------------
   Mesh smesh = BuildMaskMesh(nx, ny, nz, Lx, Ly, Lz);
   ParMesh pmesh(MPI_COMM_WORLD, smesh);
   smesh.Clear();
   const int dim = pmesh.Dimension();

   // --- 5. FE space --------------------------------------------------------
   H1_FECollection fec(order, dim);
   ParFiniteElementSpace fespace(&pmesh, &fec);
   const HYPRE_BigInt ndofs = fespace.GlobalTrueVSize();
   if (myid == 0 && !csv)
   {
      cout << "Material element counts (attr -> #elements):\n";
      Array<int> cnt(4); cnt = 0;
      for (int e = 0; e < pmesh.GetNE(); e++)
      {
         cnt[pmesh.GetAttribute(e)]++;
      }
      cout << "  1 absorber  : " << cnt[1] << "\n"
           << "  2 multilayer: " << cnt[2] << "\n"
           << "  3 substrate : " << cnt[3] << "\n"
           << "Global DOFs   : " << ndofs << "\n";
   }

   // --- 6. Initial condition ----------------------------------------------
   ParGridFunction u_gf(&fespace);
   ConstantCoefficient u0(T_REF);
   u_gf.ProjectCoefficient(u0);
   Vector u; u_gf.GetTrueDofs(u);

   // --- 7. Source coefficient ---------------------------------------------
   SourceParams src_params;
   src_params.x0 = 0.5 * Lx;
   src_params.y0 = 0.5 * Ly;
   EUVSourceCoeff src_coeff(src_params);

   // --- 8. Operator --------------------------------------------------------
   const AssemblyLevel asm_level = use_pa ? AssemblyLevel::PARTIAL
                                          : AssemblyLevel::LEGACY;
   MaskConductionOperator oper(fespace, asm_level, &src_coeff, u);

   // --- 9. Time stepping (backward Euler) ---------------------------------
   BackwardEulerSolver ode_solver;
   ode_solver.Init(oper);

   StopWatch total; total.Start();
   double t = 0.0;
   for (int step = 0; step < nsteps; step++)
   {
      // Rebuild K(T_n) and source RHS at t_{n+1} for next implicit solve.
      oper.SetParameters(u, t + dt);
      ode_solver.Step(u, t, dt);
   }
   total.Stop();

   // --- 10. Report ---------------------------------------------------------
   const double t_total      = total.RealTime();
   const double t_setparams  = oper.sw_setparams.RealTime();
   const double t_assembleQ  = oper.sw_assemble_src.RealTime();
   const double t_form_T     = oper.sw_form_T.RealTime();
   const double t_solve      = oper.sw_solve.RealTime();
   const long long iters     = oper.total_cg_iters;
   const int   nsolves       = oper.n_solves;
   const double dofs_per_sec = (nsolves > 0)
      ? (static_cast<double>(ndofs) * iters / t_solve) : 0.0;

   if (myid == 0)
   {
      if (csv)
      {
         // Single CSV row, easy to grep / paste into a sheet.
         // Header (commented) printed first time only — caller can prepend.
         cout << "asm,device,order,nx,ny,nz,dofs,nsteps,dt,"
                 "t_total,t_setparams,t_assembleQ,t_form_T,t_solve,"
                 "cg_iters,cg_per_solve,dofs_per_sec\n";
         cout << (use_pa ? "PA" : "FA") << ","
              << device_str << ","
              << order << ","
              << nx << "," << ny << "," << nz << ","
              << ndofs << ","
              << nsteps << "," << dt << ","
              << t_total << ","
              << t_setparams << ","
              << t_assembleQ << ","
              << t_form_T << ","
              << t_solve << ","
              << iters << ","
              << (nsolves ? double(iters)/nsolves : 0.0) << ","
              << dofs_per_sec << "\n";
      }
      else
      {
         cout << fixed << setprecision(4);
         cout << "\n==================== Timing summary ====================\n"
              << "Assembly      : " << (use_pa ? "PA" : "FA") << "\n"
              << "Device        : " << device_str << "\n"
              << "Order p       : " << order << "\n"
              << "DOFs (global) : " << ndofs << "\n"
              << "# time steps  : " << nsteps << "\n"
              << "Total wall    : " << t_total      << " s\n"
              << "  SetParams   : " << t_setparams  << " s   (K rebuild)\n"
              << "  Assemble Q  : " << t_assembleQ  << " s\n"
              << "  Form T      : " << t_form_T     << " s   (M + dt K setup)\n"
              << "  CG solve    : " << t_solve      << " s\n"
              << "CG iters tot. : " << iters
              << "  (avg " << (nsolves ? double(iters)/nsolves : 0.0)
              << " / solve)\n"
              << "Throughput    : " << dofs_per_sec
              << " dof*iter / s\n"
              << "========================================================\n";
      }
   }

   return 0;
}

// ===========================================================================
//  MaskConductionOperator implementation
// ===========================================================================
MaskConductionOperator::MaskConductionOperator(ParFiniteElementSpace &fes,
                                               AssemblyLevel level,
                                               EUVSourceCoeff *src,
                                               const Vector &u_init)
   : TimeDependentOperator(fes.GetTrueVSize(), 0.0),
     fespace(fes),
     asm_level(level),
     M_solver(fes.GetComm()),
     T_solver(fes.GetComm()),
     T_gf(&fes),
     k_coeff(&T_gf),
     source_coeff(src),
     b_vec(fes.GetTrueVSize()),
     z(fes.GetTrueVSize())
{
   const double rel_tol = 1e-8;
   b_vec.UseDevice(true);
   z.UseDevice(true);

   // --- Mass ---
   M = new ParBilinearForm(&fespace);
   M->SetAssemblyLevel(asm_level);
   M->AddDomainIntegrator(new MassIntegrator(rho_cp_coeff));
   M->Assemble();
   M->FormSystemMatrix(ess_tdof_list, Mop);

   M_solver.iterative_mode = false;
   M_solver.SetRelTol(rel_tol);
   M_solver.SetAbsTol(0.0);
   M_solver.SetMaxIter(200);
   M_solver.SetPrintLevel(0);
   if (asm_level == AssemblyLevel::PARTIAL)
   {
      M_prec.reset(new OperatorJacobiSmoother(*M, ess_tdof_list));
   }
   else
   {
      auto *p = new HypreSmoother();
      p->SetType(HypreSmoother::Jacobi);
      M_prec.reset(p);
   }
   M_solver.SetPreconditioner(*M_prec);
   M_solver.SetOperator(*Mop);

   // --- T-solver scaffold (operator/prec set per ImplicitSolve) ---
   T_solver.iterative_mode = false;
   T_solver.SetRelTol(rel_tol);
   T_solver.SetAbsTol(0.0);
   T_solver.SetMaxIter(200);
   T_solver.SetPrintLevel(0);

   // --- Linear form for source ---
   b_form = new ParLinearForm(&fespace);
   b_form->AddDomainIntegrator(new DomainLFIntegrator(*source_coeff));

   // Initial K(T_0) and source at t=0
   SetParameters(u_init, 0.0);
}

void MaskConductionOperator::SetParameters(const Vector &u, double t)
{
   sw_setparams.Start();

   // Bring current temperature into a GridFunction so k(T) can read it.
   T_gf.SetFromTrueDofs(u);

   // Re-build K with the lagged k(T_n). For PA, this triggers re-evaluation
   // of the per-quadrature diffusion tensor D = w * J^{-T} * k(T_q) * J^{-1} * det J.
   // For FA, it re-assembles the sparse matrix.
   delete K;
   K = new ParBilinearForm(&fespace);
   K->SetAssemblyLevel(asm_level);
   K->AddDomainIntegrator(new DiffusionIntegrator(k_coeff));
   K->Assemble();
   K->FormSystemMatrix(ess_tdof_list, Kop);

   sw_setparams.Stop();

   // Refresh source RHS at the (new) time.
   sw_assemble_src.Start();
   source_coeff->SetTime(t);
   b_form->Assemble();
   b_form->ParallelAssemble(b_vec);
   sw_assemble_src.Stop();

   // Force T-operator rebuild on next ImplicitSolve since K changed.
   T_oper.reset();
   current_dt = 0.0;
}

void MaskConductionOperator::Mult(const Vector &u, Vector &du_dt) const
{
   // Explicit RHS:  du_dt = M^{-1} ( -K u + b )
   Kop->Mult(u, z);
   z.Neg();
   z.Add(1.0, b_vec);
   const_cast<CGSolver&>(M_solver).Mult(z, du_dt);
}

void MaskConductionOperator::ImplicitSolve(const double dt,
                                           const Vector &u, Vector &k)
{
   // Solve (M + dt*K) k = -K u + b, k = du/dt.
   if (!T_oper || dt != current_dt)
   {
      sw_form_T.Start();
      T_oper.reset(new TOperator(Mop.Ptr(), Kop.Ptr(), dt));
      current_dt = dt;

      // Preconditioner choice:
      //   PA: Jacobi smoother on M (cheap, often enough for short timesteps).
      //   FA: HypreSmoother (Gauss-Seidel) — could be BoomerAMG via FormSystemMatrix.
      if (asm_level == AssemblyLevel::PARTIAL)
      {
         T_prec.reset(new OperatorJacobiSmoother(*M, ess_tdof_list));
      }
      else
      {
         auto *p = new HypreSmoother();
         p->SetType(HypreSmoother::Jacobi);
         T_prec.reset(p);
      }
      T_solver.SetPreconditioner(*T_prec);
      T_solver.SetOperator(*T_oper);
      sw_form_T.Stop();
   }

   sw_solve.Start();
   Kop->Mult(u, z);
   z.Neg();
   z.Add(1.0, b_vec);
   T_solver.Mult(z, k);
   sw_solve.Stop();

   total_cg_iters += T_solver.GetNumIterations();
   n_solves++;
}

MaskConductionOperator::~MaskConductionOperator()
{
   delete b_form;
   delete K;
   delete M;
}