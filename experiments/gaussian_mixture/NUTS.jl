# Project: Compound Auxiliary Metropolis - accompanying experiments
# File:    Gaussian mixture experiment using NUTS via Stan
# Authors: Renny Doig and Liangliang Wang


# Preliminaries ----------------------------------------------------------------

# load global libraries
using MPI, MPIPreferences, DataFrames, CSV, Printf, Distributions, StatsBase, LinearAlgebra, Random
using Stan, StanSample, MCMCChains

# initialize the multiple processes and store process information
MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
n_procs = MPI.Comm_size(comm)

include("../../functions/helper_functions.jl")

# results directory
res_dir = "../../results/gaussian_mixture/NUTS"
mkpath(res_dir)


# Target distribution code -----------------------------------------------------

GM_model = "data {
  real dist;
}

transformed data {
	matrix[5,2] M = [[0,0], [dist,dist], [-dist,-dist], [dist,-dist], [-dist,dist]];
	vector[5] weights = [0.1, 0.2, 0.4, 0.2, 0.1]';
}

parameters {
  vector[2] x;
} 

model {
	target += log_sum_exp([log(0.1) + multi_normal_lpdf(x | [0,0], diag_matrix([1,1]')),
												log(0.2) + multi_normal_lpdf(x | [dist,dist], diag_matrix([1,1]')),
												log(0.4) + multi_normal_lpdf(x | [-dist,-dist], diag_matrix([1,1]')),
												log(0.2) + multi_normal_lpdf(x | [dist, -dist], diag_matrix([1,1]')),
												log(0.1) + multi_normal_lpdf(x | [-dist,dist], diag_matrix([1,1]'))]);
}
";

# Run experiment ---------------------------------------------------------------

N_iters = 100000
reps = 50

dist_vec = [5., 10., 15., 20., 25., 30.]

# generate baseline samples for computing the KS distance
KS_baseline = [Vector{Float64}(undef, 100000) for i in eachindex(dist_vec)]
for (i, dist) in enumerate(dist_vec)
	means = [[0,0], [dist, dist], [-dist,-dist], [dist,-dist], [-dist,dist]]
	comp_weights = [0.1, 0.2, 0.4, 0.2, 0.1]
	KS_baseline[i] = rand(MixtureModel([MvNormal(means[i], I(2)) for i in 1:5]), 50000)[1,:]
end

# initialize base Stan model
stan_model = SampleModel("gaussian_mixture", GM_model)

# allocating runs to each process
runs_per_process = div(reps, n_procs) + (rank < rem(reps, n_procs) ? 1 : 0)
local_run_ids = collect((rank * (reps / n_procs) + 1):(rank * (reps / n_procs) + runs_per_process))
setting_cols = ["rep", "dist"]
result_cols = ["runtime"; "KS"]
n_cols = length(setting_cols) + length(result_cols)
local_results = DataFrame([Vector{Any}() for _ in 1:n_cols], [setting_cols; result_cols])

base_seed = 1

for (i,dist) in enumerate(dist_vec)
	# define data
	GM_data = Dict("dist" => dist)
	if rank == 0
		println("Distance: $dist")
	end
	for id in local_run_ids
		curr_seed = base_seed + (i-1)*reps + id
		runtime = @elapsed result_obj = stan_sample(stan_model; data=GM_data, num_chains=1, num_samples=N_iters, num_warmups=Int(ceil(N_iters*0.5)), seed=Int(curr_seed))
		result_df = read_samples(stan_model, :dataframe)
		D = ksdist(Matrix(result_df)[:,1], KS_baseline[i])
		push!(local_results, [id, dist, runtime, D])
		println("Completed run $(id).")
	end
end

CSV.write("$(res_dir)/out$(rank).csv", local_results)
MPI.Barrier(comm)
