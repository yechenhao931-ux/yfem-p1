// Copyright (c) 2010-2025, Lawrence Livermore National Security, LLC. Produced
// at the Lawrence Livermore National Laboratory. All Rights reserved. See files
// LICENSE and NOTICE for details. LLNL-CODE-806117.
//
// This file is part of the MFEM library. For more information and source code
// availability visit https://mfem.org.
//
// MFEM is free software; you can redistribute it and/or modify it under the
// terms of the BSD-3 license. We welcome feedback and contributions, see file
// CONTRIBUTING.md for details.

// Implementation of data types for sparse matrix smoothers

#include "vector.hpp"
#include "matrix.hpp"
#include "sparsemat.hpp"
#include "sparsesmoothers.hpp"
#include <iostream>
#include <vector>

#if defined(MFEM_USE_OPENMP) || defined(_OPENMP)
#include <omp.h>
#endif

namespace mfem
{

void SparseSmoother::SetOperator(const Operator &a)
{
   oper = dynamic_cast<const SparseMatrix*>(&a);
   if (oper == NULL)
   {
      mfem_error("SparseSmoother::SetOperator : not a SparseMatrix!");
   }
   height = oper->Height();
   width = oper->Width();
}

// Greedy graph coloring of the matrix's symbolic structure. Two rows i and j
// receive different colors if they are graph neighbors (i.e. there is a
// non-zero in (i, j) or (j, i)). For symmetric / structurally symmetric
// matrices, walking the row pattern of i finds all of its dependencies, which
// is the case for SPD finite-element matrices used with PCG + GS smoothing.
void GSSmoother::EnsureColoring() const
{
   if (num_colors > 0) { return; }
   if (oper == NULL || !oper->Finalized()) { return; }
   const int n = oper->Height();
   if (n == 0) { return; }

   const int *Ip = oper->HostReadI();
   const int *Jp = oper->HostReadJ();

   std::vector<int> row_color(n, -1);
   // last_seen[c] == i means color c is already used by some neighbor of i and
   // therefore cannot be assigned to row i. Using the row index as a
   // generation counter avoids re-zeroing this array per row.
   std::vector<int> last_seen;

   int max_c = -1;
   for (int i = 0; i < n; i++)
   {
      const int begin = Ip[i];
      const int end = Ip[i+1];
      for (int k = begin; k < end; k++)
      {
         const int j = Jp[k];
         if (j == i || j < 0 || j >= n) { continue; }
         const int cj = row_color[j];
         if (cj < 0) { continue; }
         if (cj >= (int)last_seen.size()) { last_seen.resize(cj + 1, -1); }
         last_seen[cj] = i;
      }
      int my_color = (int)last_seen.size();
      for (int c = 0; c < (int)last_seen.size(); c++)
      {
         if (last_seen[c] != i) { my_color = c; break; }
      }
      row_color[i] = my_color;
      if (my_color > max_c) { max_c = my_color; }
   }

   const int nc = max_c + 1;
   num_colors = nc;
   color_offsets.SetSize(nc + 1);
   for (int c = 0; c <= nc; c++) { color_offsets[c] = 0; }
   for (int i = 0; i < n; i++) { color_offsets[row_color[i] + 1]++; }
   for (int c = 0; c < nc; c++) { color_offsets[c+1] += color_offsets[c]; }
   color_perm.SetSize(n);
   std::vector<int> tmp(color_offsets.GetData(), color_offsets.GetData() + nc);
   for (int i = 0; i < n; i++)
   {
      const int c = row_color[i];
      color_perm[tmp[c]++] = i;
   }
}

void GSSmoother::EnsureDiagIndices() const
{
   if (oper == NULL || !oper->Finalized()) { return; }
   const int n = oper->Height();
   if (diag_idx.Size() == n) { return; }
   const int *Ip = oper->HostReadI();
   const int *Jp = oper->HostReadJ();
   diag_idx.SetSize(n);
   for (int i = 0; i < n; i++)
   {
      int d = -1;
      const int begin = Ip[i];
      const int end = Ip[i+1];
      for (int j = begin; j < end; j++)
      {
         if (Jp[j] == i) { d = j; break; }
      }
      diag_idx[i] = d;
   }
}

void GSSmoother::GaussSeidelForwardOMP(const Vector &x, Vector &y) const
{
   const int *Ip = oper->HostReadI();
   const int *Jp = oper->HostReadJ();
   const real_t *Ap = oper->HostReadData();
   const real_t *xp = x.HostRead();
   real_t *yp = y.HostReadWrite();
   const int *off = color_offsets.HostRead();
   const int *perm = color_perm.HostRead();
   const int *di = diag_idx.HostRead();
   const int nc = num_colors;

   // Launch a single parallel region and reuse the workers across all colors;
   // the implicit barrier at the end of each `omp for` guarantees the
   // dependency between colors. This avoids fork/join overhead per color.
   //
   // The inner loop uses the cached diagonal index `d = di[i]` to split the
   // accumulation into two branch-free pieces (j < d and j > d). The compiler
   // can vectorize each piece independently.
   #pragma omp parallel
   {
      for (int c = 0; c < nc; c++)
      {
         const int begin = off[c];
         const int end = off[c+1];
         #pragma omp for schedule(static)
         for (int p = begin; p < end; p++)
         {
            const int i = perm[p];
            const int d = di[i];
            const int row_begin = Ip[i];
            const int row_end = Ip[i+1];
            real_t sum = 0.0;
            if (d >= 0)
            {
               for (int j = row_begin; j < d; j++)
               {
                  sum += Ap[j] * yp[Jp[j]];
               }
               for (int j = d + 1; j < row_end; j++)
               {
                  sum += Ap[j] * yp[Jp[j]];
               }
               if (Ap[d] != 0.0) { yp[i] = (xp[i] - sum) / Ap[d]; }
               else if (xp[i] == sum) { yp[i] = sum; }
            }
            else
            {
               // Fallback: no diagonal entry was found. Walk the row scalarly.
               for (int j = row_begin; j < row_end; j++)
               {
                  sum += Ap[j] * yp[Jp[j]];
               }
               if (xp[i] == sum) { yp[i] = sum; }
            }
         }
      }
   }
}

void GSSmoother::GaussSeidelBackwardOMP(const Vector &x, Vector &y) const
{
   const int *Ip = oper->HostReadI();
   const int *Jp = oper->HostReadJ();
   const real_t *Ap = oper->HostReadData();
   const real_t *xp = x.HostRead();
   real_t *yp = y.HostReadWrite();
   const int *off = color_offsets.HostRead();
   const int *perm = color_perm.HostRead();
   const int *di = diag_idx.HostRead();
   const int nc = num_colors;

   #pragma omp parallel
   {
      for (int c = nc - 1; c >= 0; c--)
      {
         const int begin = off[c];
         const int end = off[c+1];
         #pragma omp for schedule(static)
         for (int p = begin; p < end; p++)
         {
            const int i = perm[p];
            const int d = di[i];
            const int row_begin = Ip[i];
            const int row_end = Ip[i+1];
            real_t sum = 0.0;
            if (d >= 0)
            {
               for (int j = row_begin; j < d; j++)
               {
                  sum += Ap[j] * yp[Jp[j]];
               }
               for (int j = d + 1; j < row_end; j++)
               {
                  sum += Ap[j] * yp[Jp[j]];
               }
               if (Ap[d] != 0.0) { yp[i] = (xp[i] - sum) / Ap[d]; }
               else if (xp[i] == sum) { yp[i] = sum; }
            }
            else
            {
               for (int j = row_begin; j < row_end; j++)
               {
                  sum += Ap[j] * yp[Jp[j]];
               }
               if (xp[i] == sum) { yp[i] = sum; }
            }
         }
      }
   }
}

/// Matrix vector multiplication with GS Smoother.
void GSSmoother::Mult(const Vector &x, Vector &y) const
{
   if (!iterative_mode)
   {
      y = 0.0;
   }

#if defined(_OPENMP)
   // Use multi-color parallel Gauss-Seidel when at least three OpenMP threads
   // are available and the underlying matrix is in CSR (Finalized) form. With
   // fewer threads the per-color barrier overhead can outweigh the benefit
   // from parallel work since the matrix coloring tends to produce many
   // small-to-medium sized colors for high-order finite element problems.
   // The coloring is built once and cached on the smoother instance.
   const int max_threads = omp_get_max_threads();
   const bool use_omp = (max_threads >= 3) &&
                        (oper != NULL) && oper->Finalized();
   if (use_omp)
   {
      EnsureColoring();
      EnsureDiagIndices();
      if (num_colors > 0)
      {
         for (int i = 0; i < iterations; i++)
         {
            if (type != 2) { GaussSeidelForwardOMP(x, y); }
            if (type != 1) { GaussSeidelBackwardOMP(x, y); }
         }
         return;
      }
   }
#endif

   for (int i = 0; i < iterations; i++)
   {
      if (type != 2)
      {
         oper->Gauss_Seidel_forw(x, y);
      }
      if (type != 1)
      {
         oper->Gauss_Seidel_back(x, y);
      }
   }
}

/// Create the Jacobi smoother.
DSmoother::DSmoother(const SparseMatrix &a, int t, real_t s, int it)
   : SparseSmoother(a)
{
   type = t;
   scale = s;
   iterations = it;
}

/// Matrix vector multiplication with Jacobi smoother.
void DSmoother::Mult(const Vector &x, Vector &y) const
{
   if (!iterative_mode && type == 0 && iterations == 1)
   {
      oper->DiagScale(x, y, scale, use_abs_diag);
      return;
   }

   z.SetSize(width);

   Vector *r = &y, *p = &z;

   if (iterations % 2 == 0)
   {
      Swap<Vector*>(r, p);
   }

   if (!iterative_mode)
   {
      *p = 0.0;
   }
   else if (iterations % 2)
   {
      *p = y;
   }
   for (int i = 0; i < iterations; i++)
   {
      if (type == 0)
      {
         oper->Jacobi(x, *p, *r, scale, use_abs_diag);
      }
      else if (type == 1)
      {
         oper->Jacobi2(x, *p, *r, scale);
      }
      else if (type == 2)
      {
         oper->Jacobi3(x, *p, *r, scale);
      }
      else
      {
         mfem_error("DSmoother::Mult wrong type");
      }
      Swap<Vector*>(r, p);
   }
}

}
