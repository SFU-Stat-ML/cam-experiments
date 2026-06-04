# Project: Compound Auxiliary Metropolis - accompanying experiments
# File:    Banana distribution experiment using component-wise CAM
# Authors: Renny Doig and Liangliang Wang


# Preliminaries ----------------------------------------------------------------

# load libraries
using MPI, MPIPreferences, DataFrames, CSV, Printf, Distributions, StatsBase, LinearAlgebra, Random, MCMCChains

# initialize multiple processes and store process information
MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
n_procs = MPI.Comm_size(comm)

# source functions
include("../../functions/CAM_componentwise.jl")
include("../../functions/helper_functions.jl")
include("../../functions/ASMC.jl")

# results directory
res_dir = "../../results/banana/componentwise"
mkpath(res_dir)


# Target distribution ----------------------------------------------------------

# sampled values = [x1,...,x5]
# fixed values = [B]
function log_target(fixed, sampled)
	x1 = sampled[1]
	x2 = sampled[2]
	x3 = sampled[3]
	x4 = sampled[4]
	x5 = sampled[5]

	return -x1^2/200 - 0.5*(x2+(10^fixed)*x1^2-100*(10^fixed))^2 - 0.5*(x3^2+x4^2+x5^2)
end

global dimension = 5

# initialization distribution
function init()
	return rand(Normal(), dimension)
end


# Auxiliary samplers -----------------------------------------------------------

struct Discrete_sampler
	dim::Integer
	Discrete_sampler(dim) = new(dim)
end
function aux_sample(s::Discrete_sampler)
	# define a 5D grid: 21 equally spaced points along [-50, 50] in each dimension
	grid_points = -20:2:20
	# sample uniformly across grid for each dimension
	Z = sample(grid_points, s.dim)
	return (Z=Z, CovZ=ones(s.dim)) 
end
function Base.show(io::IO, obj::Discrete_sampler)
	print(io, "Discrete")
end

struct Gaussian_sampler
	dim::Integer
	SD::Float64
	Gaussian_sampler(dim, SD) = new(dim, SD)
end
function aux_sample(s::Gaussian_sampler)
	return (Z = rand(Normal(0,s.SD), s.dim), CovZ = ones(s.dim))
end
function Base.show(io::IO, obj::Gaussian_sampler)
	print(io, "Gaussian")
end

# initialization distribution needed to set up ASMC auxiliaries
struct init_asmc <: ContinuousMultivariateDistribution
	dim::Int
	init_asmc(dim) = new(Int(dim))
end
Distributions.rand(d::init_asmc) = rand(Normal(), d.dim)
Distributions.logpdf(::init_asmc, x::Vector{<:Real}) = sum(logpdf.(Normal(), x))

struct ASMC_post_sampler
	K::Integer
	X::Array
	Cov::Array
	W::Vector
	R::Integer
	function ASMC_post_sampler(dim::Integer, B)
		# number of particles
		K = 1000
		# proposal covariance
		Cov_asmc = ones(dim)*0.5
		# algorithm parameters
		asmc_param = (array_init_size=100, eps=0.5, phi=0.8)
		# prior and reference densities
		prior(x) = 0
		reference(x) = sum(logpdf.(Normal(), x))
		particles = ASMC(K, Cov_asmc, asmc_param, init_asmc(dim), B, log_target, prior, reference, false)
		Cov_est = cov(particles.theta[particles.R,:,:], weights(particles.W[particles.R,:]))
		new(K, particles.theta[particles.R,:,:], Cov_est, particles.W[particles.R,:], particles.R)
	end
end
function aux_sample(s::ASMC_post_sampler)
	k = sample(1:s.K, pweights(s.W), 1)
	Z = s.X[k, :]
	return (Z=vec(Z), CovZ=diag(s.Cov))
end
function Base.show(io::IO, obj::ASMC_post_sampler)
	print(io, "ASMC-post")
end

struct ASMC_all_sampler
	K::Integer
	X::Array
	Cov::Array
	W::Matrix
	R::Integer
	function ASMC_all_sampler(dim::Integer, B)
		# number of particles
		K = 1000
		# proposal covariance
		Cov_asmc = ones(dim)*0.5
		# algorithm parameters
		asmc_param = (array_init_size=100, eps=0.5, phi=0.8)
		# prior and reference densities
		prior(x) = 0
		reference(x) = sum(logpdf.(Normal(), x))
		particles = ASMC(K, Cov_asmc, asmc_param, init_asmc(dim), B, log_target, prior, reference, false)
		Cov_est = Vector{Matrix}(undef, particles.R)
		for r in 1:particles.R
			Cov_est[r] = cov(particles.theta[r,:,:], weights(particles.W[r,:]))
		end
		new(K, particles.theta, Cov_est, particles.W, particles.R)
	end
end
function aux_sample(s::ASMC_all_sampler)
	r = sample(1:s.R)
	k = sample(1:s.K, pweights(s.W[r,:]), 1)
	Z = s.X[r,k, :]
	return (Z=vec(Z), CovZ=diag(s.Cov[r]))
end
function Base.show(io::IO, obj::ASMC_all_sampler)
	print(io, "ASMC-all")
end


# Run simulation ---------------------------------------------------------------

# total runtime for each run of the algorithm in seconds
t_max = 600.0
# number of repetitions of each algorithm
reps = 50
# vector of inverse scales
B_vec = [-2, -1.5, -1, -0.5]
# vector of number of candidates
M_vec = [2, 10, 100, 1000, 10000]

# manage distribution of simulations across the worker processes
runs_per_process = div(reps, n_procs) + (rank < rem(reps, n_procs) ? 1 : 0)
local_run_ids = collect((rank * (reps / n_procs) + 1):(rank * (reps / n_procs) + runs_per_process))
setting_cols = ["rep", "sampler", "M", "B"]
result_cols = ["n_total"; "n_actual"; ["ESS.$i" for i in 1:dimension]; ["Rhat.$i" for i in 1:dimension]; ["RW.$i" for i in 1:dimension]; ["Aux.$i" for i in 1:dimension]]
n_cols = length(setting_cols) + length(result_cols)
local_results = DataFrame([Vector{Any}() for _ in 1:n_cols], [setting_cols; result_cols])

# loop over dimensions
for (i, B) in enumerate(B_vec)
  if rank == 0
	  println("B = $B")
  end

	Random.seed!(i)
  samplers = [Discrete_sampler(dimension), ASMC_post_sampler(dimension, B), ASMC_all_sampler(dimension,B)]

	for (j, s) in enumerate(samplers)
		if rank == 0
      println(" Sampler = $(string(s))")
    end

		for (k, M) in enumerate(M_vec)
			if rank == 0
        println("  M = $M")
			end

			K = 1

      # set base seed for all reps so that each simulation has a unique seed
			base_seed = length(B_vec) + (k-1)*reps + (j-1)*length(M_vec)*reps + (k-1)*length(samplers)*length(M_vec)*reps

			for id in local_run_ids
				results = ATM_CW(t_max, M, K, init, s, B, log_target, Int(base_seed+id))
				iters = results.n_iter
				n_actual = get_burnin(results.X, iters)
				n0 = Int.(iters - n_actual)
				prop_RW = mean.(eachcol(results.candidates[n0:end,:] .== 1))
				prop_Aux = mean.(eachcol(results.candidates[n0:end,:] .== 2))
				ESS = ess.(eachcol(results.X[n0:end,:]), relative=true)
				Rhat = rhat.(eachcol(results.X[n0:end,:]))
				push!(local_results, [id; string(s); M; B; iters; n_actual; ESS; Rhat; prop_RW; prop_Aux])
				GC.gc()
			end
		end
	end
end

CSV.write("$(res_dir)/out$rank.csv", local_results)
MPI.Barrier(comm)
