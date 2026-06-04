# Project: Compound Auxiliary Metropolis - accompanying experiments
# File:    Banana distribution experiment using NUTS via Stan
# Authors: Renny Doig and Liangliang Wang


# Preliminaries ----------------------------------------------------------------

# load libraries
using MPI, MPIPreferences, DataFrames, CSV, Printf, Distributions, StatsBase, LinearAlgebra, Random
using Stan, StanSample, MCMCChains

# initialize the multiple processes and store process information
MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
n_procs = MPI.Comm_size(comm)

include("../../functions/helper_functions.jl")

# results directory
res_dir = "../../results/banana/NUTS"
mkpath(res_dir)



# Target distribution code -----------------------------------------------------

banana_model = "data {
  real B;
}

parameters {
  vector[5] x;
} 

model {
  target += -x[1]^2/200 - 0.5*(x[2]+(10^B)*x[1]^2-100*(10^B))^2 - 0.5*(x[3]^2+x[4]^2+x[5]^2);
}
";

dimension = 5

# Run experiment ---------------------------------------------------------------

N_iters = 100000
reps = 25

B_vec = [-2, -1.5, -1, -0.5]

# initialize base Stan model
stan_model = SampleModel("banana", banana_model)

# allocating runs to each process
runs_per_process = div(reps, n_procs) + (rank < rem(reps, n_procs) ? 1 : 0)
local_run_ids = collect((rank * (reps / n_procs) + 1):(rank * (reps / n_procs) + runs_per_process))
setting_cols = ["rep", "B"]
result_cols = ["runtime"; ["ESS.$i" for i in 1:dimension]; ["Rhat.$i" for i in 1:dimension]]
n_cols = length(setting_cols) + length(result_cols)
local_results = DataFrame([Vector{Any}() for _ in 1:n_cols], [setting_cols; result_cols])

base_seed = 1

for (i,B) in enumerate(B_vec)
	# define data
	banana_data = Dict("B" => B)
	if rank == 0
		println("B = $B")
	end
	for id in local_run_ids
		curr_seed = base_seed + (i-1)*reps + id
		runtime = @elapsed result_obj = stan_sample(stan_model; data=banana_data, num_chains=1, num_samples=N_iters, num_warmups=Int(ceil(N_iters*0.5)), seed=Int(curr_seed))
		result_df = read_samples(stan_model, :dataframe)
		ESS = ess.(eachcol(result_df), relative=true)
		Rhat = rhat.(eachcol(result_df))
		push!(local_results, [id; B; runtime; ESS; Rhat])
		println("Completed run $(id).")
	end
end

CSV.write("$(res_dir)/out$(rank).csv", local_results)
MPI.Barrier(comm)
