function result = score(solutionFile, crossingsFile)
%SCORE  Score a solution of the light cart-pole benchmark against the reference.
%
%   SCORE('solution.csv') scores the state at the 1001 benchmark output times
%   (0 to 10 s, step 0.01 s). Each row holds
%
%       t  x  theta  [xdot  thetadot]
%
%   separated by commas, spaces or tabs; lines that do not start with a number
%   (headers, comments) are skipped. Without the velocities, velocity and energy
%   errors are not reported.
%
%   SCORE('solution.csv', 'solution_crossings.csv') also scores the same columns at
%   the times listed in crossing_times.txt: 101 points spaced 0.5 microseconds
%   apart around each of the 11 passages of the pole through the vertical.
%
%   RESULT = SCORE(...) returns the scores in a struct. Works in MATLAB (R2016b or
%   later) and GNU Octave (7 or later). Keep this file in the kit's folder, next to
%   problem.json and the reference files.

here = fileparts(mfilename('fullpath'));
problem = jsondecode(fileread(fullfile(here, 'problem.json')));
P = problem.parameters;
l = P.l_pole_m;
E0 = problem.energy.E0_J;
thr = problem.error_definition.acceptance_threshold;
timeTol = 1e-9;

ref = read_table(fullfile(here, 'reference.csv'));      % t x theta xdot thetadot E-E0
S = read_table(solutionFile);
check_shape(S, solutionFile);
check_times(S(:, 1), ref(:, 1), solutionFile, timeTol);

dx = S(:, 2) - ref(:, 2);
dth = S(:, 3) - ref(:, 3);
e = sqrt(mean((dx / l).^2 + dth.^2));
result.e = e;
result.threshold = thr;
result.pass = e <= thr;
result.x = stats(dx);
result.theta = stats(dth);
hasV = size(S, 2) == 5;
if hasV
    result.xdot = stats(S(:, 4) - ref(:, 4));
    result.thetadot = stats(S(:, 5) - ref(:, 5));
    E = energy(P, S(:, 2), S(:, 3), S(:, 4), S(:, 5));
    result.energy_max_abs_E_minus_E0 = max(abs(E - E0));
end

fprintf('Light cart-pole benchmark: score\n%s\n', repmat('=', 1, 64));
verdict = 'FAIL';
if result.pass, verdict = 'PASS'; end
fprintf('Benchmark error e = %.3e   threshold %g   %s\n\n', e, thr, verdict);
fprintf('%-18s%14s%14s\n', 'quantity', 'RMS error', 'max |error|');
fprintf('%-18s%14.3e%14.3e\n', 'x (m)', result.x.rms, result.x.max);
fprintf('%-18s%14.3e%14.3e\n', 'theta (rad)', result.theta.rms, result.theta.max);
if hasV
    fprintf('%-18s%14.3e%14.3e\n', 'xdot (m/s)', result.xdot.rms, result.xdot.max);
    fprintf('%-18s%14.3e%14.3e\n', 'thetadot (rad/s)', result.thetadot.rms, result.thetadot.max);
    fprintf('\nEnergy drift: max |E - E0| = %.3e J over the 1001 output times\n', ...
            result.energy_max_abs_E_minus_E0);
end

if nargin > 1 && ~isempty(crossingsFile)
    cref = read_table(fullfile(here, 'reference_crossings.csv'));  % k tau t x theta xdot thetadot
    cr = read_table(fullfile(here, 'crossings.csv'));              % k t_cross thetadot
    C = read_table(crossingsFile);
    check_shape(C, crossingsFile);
    check_times(C(:, 1), cref(:, 3), crossingsFile, timeTol);
    peak = problem.crossings.peak_abs_thetadot_rad_per_s;
    hasVc = size(C, 2) == 5;
    fprintf('\nPassages through the vertical (windows of +-50 us, 0.5 us spacing)\n');
    fprintf('%3s%16s%11s%11s%11s', 'k', 't_cross (s)', 'dt_cross', 'max|dx|', 'max|dth|');
    if hasVc
        fprintf('%11s%11s%11s%11s', 'max|dxd|', 'max|dthd|', 'peak err', 'max|dE|');
    end
    fprintf('\n');
    for i = 1:size(cr, 1)
        k = cr(i, 1);
        tk = cr(i, 2);
        m = cref(:, 1) == k;
        Sk = C(m, :);
        Rk = cref(m, :);
        row.k = k;
        row.t_cross_ref = tk;
        row.x_max = max(abs(Sk(:, 2) - Rk(:, 4)));
        row.theta_max = max(abs(Sk(:, 3) - Rk(:, 5)));
        tc = crossing_time(Sk(:, 1), Sk(:, 3));
        if isempty(tc), row.t_cross_error = NaN; else, row.t_cross_error = tc - tk; end
        fprintf('%3d%16.10f%11.2e%11.2e%11.2e', k, tk, row.t_cross_error, row.x_max, row.theta_max);
        if hasVc
            row.xdot_max = max(abs(Sk(:, 4) - Rk(:, 6)));
            row.thetadot_max = max(abs(Sk(:, 5) - Rk(:, 7)));
            row.peak_thetadot_rel_error = (max(abs(Sk(:, 5))) - peak) / peak;
            Ek = energy(P, Sk(:, 2), Sk(:, 3), Sk(:, 4), Sk(:, 5));
            row.energy_max = max(abs(Ek - E0));
            fprintf('%11.2e%11.2e%11.2e%11.2e', row.xdot_max, row.thetadot_max, ...
                    row.peak_thetadot_rel_error, row.energy_max);
        end
        fprintf('\n');
        result.crossings(i) = row;
    end
    fprintf('dt_cross: submitted crossing time minus exact, from a linear interpolation of theta;\n');
    fprintf('          NaN means theta did not change sign inside the window, i.e. the crossing\n');
    fprintf('          is out of place by more than 50 us;\n');
    fprintf('peak err: relative error in the largest |thetadot| on the window grid.\n');
end
end


function A = read_table(path)
fid = fopen(path, 'r');
if fid < 0, error('score:file', 'cannot open %s', path); end
rows = {};
line = fgetl(fid);
while ischar(line)
    s = strtrim(strrep(strrep(line, ',', ' '), ';', ' '));
    if ~isempty(s)
        v = sscanf(s, '%f')';
        tok = strtok(s);
        if ~isempty(v) && ~isnan(str2double(tok))
            rows{end + 1, 1} = v; %#ok<AGROW>
        end
    end
    line = fgetl(fid);
end
fclose(fid);
if isempty(rows), error('score:empty', '%s: no numeric rows found', path); end
widths = cellfun(@numel, rows);
if any(widths ~= widths(1))
    error('score:columns', '%s: rows have different numbers of columns', path);
end
A = cell2mat(rows);
end


function check_shape(A, path)
if ~any(size(A, 2) == [3 5])
    error('score:columns', ['%s: expected 3 columns (t, x, theta) or 5 ' ...
          '(t, x, theta, xdot, thetadot), found %d'], path, size(A, 2));
end
end


function check_times(ts, tr, path, tol)
if numel(ts) ~= numel(tr)
    error('score:rows', '%s: expected %d rows, found %d', path, numel(tr), numel(ts));
end
[worst, i] = max(abs(ts - tr));
if worst > tol
    error('score:times', '%s: output time in row %d is %.17g, expected %.17g', path, i, ts(i), tr(i));
end
end


function s = stats(d)
s.rms = sqrt(mean(d.^2));
s.max = max(abs(d));
end


function E = energy(P, x, th, xd, thd) %#ok<INUSL>
M = P.M_cart_kg; m = P.m_bob_kg; l = P.l_pole_m; g = P.g_m_per_s2;
E = 0.5 * (M + m) * xd.^2 + m * l * xd .* thd .* cos(th) ...
    + 0.5 * m * l^2 * thd.^2 - m * g * l * cos(th);
end


function tc = crossing_time(t, th)
% first sign change of theta, located by linear interpolation
tc = [];
z = find(th == 0, 1);
if ~isempty(z), tc = t(z); return; end
i = find(sign(th(1:end-1)) .* sign(th(2:end)) < 0, 1);
if isempty(i), return; end
tc = t(i) - th(i) * (t(i + 1) - t(i)) / (th(i + 1) - th(i));
end
