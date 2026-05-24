% Copyright (C) 2026  power_grid_resistance_matrix contributors
%
% This program is free software: you can redistribute it and/or modify
% it under the terms of the GNU General Public License as published by
% the Free Software Foundation, either version 3 of the License, or
% (at your option) any later version.
%
% This program is distributed in the hope that it will be useful,
% but WITHOUT ANY WARRANTY; without even the implied warranty of
% MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
% GNU General Public License for more details.
%
% You should have received a copy of the GNU General Public License
% along with this program.  If not, see <https://www.gnu.org/licenses/>.

% solve_pg.m
% --------------------------------------------------------------------------
% Effective-resistance solve on a resistive-mesh Laplacian:
%
%     L * v = b,     b = e_a - e_b      ->     R_eff(a, b) = v(a) - v(b)
%
% L is symmetric positive *semi*definite (rank n-1). We ground node b by
% deleting its row and column, factor the (n-1) x (n-1) SPD reduced
% Laplacian with Cholesky (sparse, AMD-reordered), back-substitute, set
% v(b) = 0, and read R_eff = v(a).
%
% Files consumed (created by pg_matrix.py):
%   data/pg_<name>.L.txt     triplet  i j val  for the Laplacian
%   data/pg_<name>.b.txt     one value per line, +1 at a, -1 at b
%   data/pg_<name>.meta.txt  key = value metadata (incl. reff_a/b, reff_ref)
% --------------------------------------------------------------------------

clear; clc;

datadir = 'data';
name    = 'N1k';                 % N5 | N20 | N200 | N1k | N1M

% ------------------------------------------------ load files & metadata
L    = load_triplets(fullfile(datadir, ['pg_' name '.L.txt']));
b    = load(           fullfile(datadir, ['pg_' name '.b.txt']));
meta = read_meta(      fullfile(datadir, ['pg_' name '.meta.txt']));

n = size(L, 1);
fprintf('Loaded "%s": n = %d, nnz(L) = %d\n', name, n, nnz(L));

% =============== Effective-resistance solve: L v = b ===================
%
% Ground node b: drop row/col b from L and entry b from the RHS. The
% reduced Laplacian is SPD (still connected, with one node tied to zero).

a_idx = meta.reff_a_1idx;
b_idx = meta.reff_b_1idx;

keep        = true(n, 1);
keep(b_idx) = false;
L_red       = L(keep, keep);
rhs_red     = b(keep);           % the -1 at row b is dropped here

p     = amd(L_red);
R     = chol(L_red(p, p));       % R upper-triangular, R'*R = L_red(p,p)
v_red = zeros(n-1, 1);
v_red(p) = R \ (R.' \ rhs_red(p));

v        = zeros(n, 1);
v(keep)  = v_red;                % v(b_idx) = 0   (grounded)

R_eff = v(a_idx) - v(b_idx);
fprintf('R_eff(node %d, node %d) = %.10g ohm', a_idx, b_idx, R_eff);
if isfield(meta, 'reff_reference') && ~isnan(meta.reff_reference)
    rel = abs(R_eff - meta.reff_reference) / max(abs(meta.reff_reference), eps);
    fprintf('   (Python ref: %.10g, rel.err = %.2e)\n', ...
            meta.reff_reference, rel);
else
    fprintf('\n');
end


% ========================== local helpers ==============================

function A = load_triplets(path)
% Read three-column "i j val" file and assemble a symmetric sparse matrix.
% If the file holds only the upper triangle, symmetrise it.
    T  = load(path);
    ii = T(:,1);  jj = T(:,2);  vv = T(:,3);
    n  = max(max(ii), max(jj));
    A  = sparse(ii, jj, vv, n, n);
    if nnz(tril(A, -1)) == 0 && nnz(triu(A, 1)) > 0
        d = spdiags(diag(A), 0, n, n);
        A = (A - d) + (A - d).' + d;     % strict-upper + strict-lower + diag
    end
end

function m = read_meta(path)
% Parse "key = value" file into a struct. Numeric values become double;
% non-numeric values are kept as strings.
    m   = struct();
    fid = fopen(path, 'r');
    cu  = onCleanup(@() fclose(fid));
    while true
        line = fgetl(fid);
        if ~ischar(line); break; end
        parts = regexp(strtrim(line), '^([^=]+?)\s*=\s*(.*)$', 'tokens', 'once');
        if isempty(parts); continue; end
        key = matlab.lang.makeValidName(parts{1});
        val = strtrim(parts{2});
        num = str2double(val);
        if ~isnan(num) || strcmpi(val, 'nan')
            m.(key) = num;
        else
            m.(key) = val;
        end
    end
end
