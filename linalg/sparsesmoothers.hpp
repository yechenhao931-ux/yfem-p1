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

#ifndef MFEM_SPARSEMATSMOOTHERS
#define MFEM_SPARSEMATSMOOTHERS

#include "../config/config.hpp"
#include "sparsemat.hpp"

namespace mfem
{

class SparseSmoother : public MatrixInverse
{
protected:
   const SparseMatrix *oper;

public:
   SparseSmoother() { oper = NULL; }

   SparseSmoother(const SparseMatrix &a)
      : MatrixInverse(a) { oper = &a; }

   void SetOperator(const Operator &a) override;
};

/// Data type for Gauss-Seidel smoother of sparse matrix
class GSSmoother : public SparseSmoother
{
protected:
   int type; // 0, 1, 2 - symmetric, forward, backward
   int iterations;

   // Cached multi-coloring of the matrix graph used to parallelize the
   // Gauss-Seidel sweep with OpenMP. The coloring is computed lazily on the
   // first call to Mult and remains valid for the lifetime of @a oper.
   //
   // color_offsets has size @a num_colors + 1 and gives the prefix sum of the
   // number of rows per color. color_perm has size oper->Height() and lists
   // the row indices grouped by color: rows of color c are
   // color_perm[color_offsets[c]] .. color_perm[color_offsets[c+1]-1].
   mutable int num_colors = 0;
   mutable Array<int> color_offsets;
   mutable Array<int> color_perm;

   // Cached diagonal index per row. diag_idx[i] is the position in the J/A
   // arrays of the (i, i) entry. Hoisting this out of the inner GS loop lets
   // the compiler split the row scan into two straight-line accumulators
   // (j < d and j > d) and avoids a per-non-zero branch.
   mutable Array<int> diag_idx;

   void EnsureColoring() const;
   void EnsureDiagIndices() const;
   void GaussSeidelForwardOMP(const Vector &x, Vector &y) const;
   void GaussSeidelBackwardOMP(const Vector &x, Vector &y) const;

public:
   /// Create GSSmoother.
   GSSmoother(int t = 0, int it = 1) { type = t; iterations = it; }

   /// Create GSSmoother.
   GSSmoother(const SparseMatrix &a, int t = 0, int it = 1)
      : SparseSmoother(a) { type = t; iterations = it; }

   /// Matrix vector multiplication with GS Smoother.
   void Mult(const Vector &x, Vector &y) const override;

   void SetOperator(const Operator &a) override
   {
      SparseSmoother::SetOperator(a);
      // Invalidate any previously computed coloring / diagonal cache.
      num_colors = 0;
      color_offsets.DeleteAll();
      color_perm.DeleteAll();
      diag_idx.DeleteAll();
   }
};

/// Data type for scaled Jacobi-type smoother of sparse matrix
class DSmoother : public SparseSmoother
{
protected:
   int type; // 0, 1, 2 - scaled Jacobi, scaled l1-Jacobi, scaled lumped-Jacobi
   real_t scale;
   int iterations;
   /// Uses abs values of the diagonal entries. Relevant only when type = 0.
   bool use_abs_diag = false;

   mutable Vector z;

public:
   /// Create Jacobi smoother.
   DSmoother(int t = 0, real_t s = 1., int it = 1)
   { type = t; scale = s; iterations = it; }

   /// Create Jacobi smoother.
   DSmoother(const SparseMatrix &a, int t = 0, real_t s = 1., int it = 1);

   /// Replace diag entries with their abs values. Relevant only when type = 0.
   void SetPositiveDiagonal(bool pos_diag = true) { use_abs_diag = pos_diag; }

   /// Matrix vector multiplication with Jacobi smoother.
   void Mult(const Vector &x, Vector &y) const override;
};

}

#endif
