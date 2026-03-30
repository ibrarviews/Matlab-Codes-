function sparse_2D_GPR_array
clc; clear; close all;

%% Parameters
M = 10; N = 10;       % Grid size (MxN array)
K = 20;               % Max number of antennas to use
lambda = 0.05;        % Sparsity penalty

% Angle grids (theta: azimuth, phi: elevation)
theta = linspace(-pi/2, pi/2, 90); 
phi = linspace(-pi/2, pi/2, 90);
[TH, PH] = meshgrid(theta, phi);

% Desired beampattern (mainlobe at broadside, Gaussian shape)
P_desired = exp(-((TH / (pi/6)).^2 + (PH / (pi/6)).^2));
P_desired = P_desired / max(P_desired(:));

%% Initial sparse array
w0 = zeros(M, N);
idx = randperm(M*N, K);
w0(idx) = 1;

%% Cost function for optimization
objective = @(w) cost_function(round(w), M, N, TH, PH, P_desired, lambda);

%% Optimization options
options = optimoptions('simulannealbnd', ...
    'Display', 'iter', ...
    'MaxIterations', 300, ...
    'PlotFcns', {@saplotbestf});

% Run Simulated Annealing
[wsparse, fval] = simulannealbnd(objective, w0, zeros(M,N), ones(M,N), options);
wsparse = round(wsparse);

%% Display optimized layout
figure;
imagesc(wsparse); axis equal tight;
colormap(gray);
title('Optimized Sparse 2D GPR Antenna Layout');
xlabel('X Position'); ylabel('Y Position');

%% Compute and plot resulting beampattern
P_final = compute_beampattern(wsparse, M, N, TH, PH);

figure;
surf(theta*180/pi, phi*180/pi, P_final, 'EdgeColor', 'none');
xlabel('\theta (deg)'); ylabel('\phi (deg)'); zlabel('Normalized Power');
title('Synthesized Beampattern');
colormap jet; colorbar;
view(2); % Top-down view

end

%% --- Function: Compute Beampattern ---
function P = compute_beampattern(w, M, N, TH, PH)
    [X, Y] = meshgrid(0:N-1, 0:M-1);
    x = X(:); y = Y(:); w = w(:);

    kx = pi * sin(TH);
    ky = pi * sin(PH);

    P = zeros(size(TH));
    for i = 1:length(w)
        if w(i)
            P = P + exp(1j * (kx .* x(i) + ky .* y(i)));
        end
    end
    P = abs(P).^2;
    P = P / max(P(:)); % Normalize
end

%% --- Function: Cost Function ---
function E = cost_function(w, M, N, TH, PH, P_desired, lambda)
    w = reshape(w, [M, N]);
    P_actual = compute_beampattern(w, M, N, TH, PH);
    E_match = sum((P_actual(:) - P_desired(:)).^2);
    E_sparse = lambda * sum(w(:));
    E = E_match + E_sparse;
end
