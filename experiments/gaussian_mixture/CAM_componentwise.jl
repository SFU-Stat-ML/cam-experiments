# Project: Compound Auxiliary Metropolis - accompanying experiments
# File:    Gaussian mixture experiment using component-wise CAM
# Authors: Renny Doig and Liangliang Wang


# Preliminaries ----------------------------------------------------------------

# load global libraries
using MPI, MPIPreferences, DataFrames, CSV, Printf, Distributions, LinearAlgebra, StatsBase, Random, MCMCChains

# initialize worker processes
MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
n_procs = MPI.Comm_size(comm)

# source functions
include("../../functions/CAM_componentwise.jl")
include("../../functions/helper_functions.jl")
include("../../functions/ASMC.jl") 

# results directory
res_dir = "../../results/gaussian_mixture/componentwise"
mkpath(res_dir)


# Target distribution ----------------------------------------------------------

function initialize_target(distance::Float64)
	# number of components
  K = 5
	# dimension
	dimension = 2
  # component means
  m1 = zeros(dimension)
  m2 = repeat([distance],dimension)
  m3 = -m2
  m4 = [repeat([distance,-distance], Int(floor(dimension/2))); repeat([distance], mod(dimension,2))]
  m5 = -m4
  mu = [m1, m2, m3, m4, m5]
  # common covariance matrix
  Sigma = I(dimension)
  # component weights
  comp_weights = [1,2,4,2,1]
  tau = comp_weights / sum(comp_weights)

  # Categorical distribution for weights
  comp_dist = Categorical(tau)
  # Component distributions
  comps = [MvNormal(mu[k], Sigma) for k in 1:K]

  return MixtureModel(comps, comp_dist)
end

# function to evaluate the log-posterior
function log_target(fixed::Distribution, sampled::Vector)
	return logpdf(fixed, sampled)
end

dimension = 2

init() = rand(Normal(0,100), 2)


# Auxiliary samplers -----------------------------------------------------------

struct Discrete_sampler end
function aux_sample(s::Discrete_sampler)
	# define a 5D grid: 21 equally spaced points along [-50, 50] in each dimension
	grid_points = -100:5:100
	# sample uniformly across grid for each dimension
	Z = sample(grid_points, dimension)
	return (Z=Z, CovZ=ones(dimension)) 
end
function Base.show(io::IO, obj::Discrete_sampler)
	print(io, "Discrete")
end

struct Gaussian_sampler
	SD::Float64
	Gaussian_sampler(SD) = new(SD)
end
function aux_sample(s::Gaussian_sampler)
	return (Z = rand(Normal(0,s.SD), dimension), CovZ = ones(dimension))
end
function Base.show(io::IO, obj::Gaussian_sampler)
	print(io, "Gaussian")
end

# initialization distribution needed to set up ASMC auxiliaries
struct init_asmc <: ContinuousMultivariateDistribution end
Distributions.rand(d::init_asmc) = rand(Normal(0,100), dimension)
Distributions.logpdf(::init_asmc, x::Vector{<:Real}) = sum(logpdf.(Normal(0,100), x))

struct ASMC_post_sampler
	K::Integer
	X::Array
	Cov::Array
	W::Vector
	R::Integer
	function ASMC_post_sampler(data::Distribution, log_target::Function)
		# number of particles
		K = 1000
		# proposal covariance
		Cov_asmc = ones(dimension)*0.5
		# algorithm parameters
		asmc_param = (array_init_size=100, eps=0.5, phi=0.85)
		# prior and reference densities
		prior(x) = 0
		reference(x) = sum(logpdf.(Normal(0,100), x))
		particles = ASMC(K, Cov_asmc, asmc_param, init_asmc(), data, log_target, prior, reference, false)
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
	function ASMC_all_sampler(data::Distribution, log_target::Function)
		# number of particles
		K = 1000
		# proposal covariance
		Cov_asmc = ones(dimension)*0.5
		# algorithm parameters
		asmc_param = (array_init_size=100, eps=0.5, phi=0.85)
		# prior and reference densities
		prior(x) = 0
		reference(x) = sum(logpdf.(Normal(0,100), x))
		particles = ASMC(K, Cov_asmc, asmc_param, init_asmc(), data, log_target, prior, reference, false)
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
t_max = 300.0
# number of repetitions of each algorithm
reps = 50
# vector of target distribution dimensions
dists = [5., 10., 15., 20., 25., 30.]
# vector of number of candidates
M_vec = [2, 10, 100, 1000, 10000]

targets = [initialize_target(d) for d in dists]
# generate baseline samples for the KS distance
KS_baseline = [rand(targets[i], 100000)[1,:] for i in eachindex(targets)]

# manage distribution of simulations across the worker processes
runs_per_process = div(reps, n_procs) + (rank < rem(reps, n_procs) ? 1 : 0)
local_run_ids = collect((rank * (reps / n_procs) + 1):(rank * (reps / n_procs) + runs_per_process))
setting_cols = ["rep", "sampler", "M", "dist"]
result_cols = ["n_total"; "n_actual"; ["RW.$i" for i in 1:dimension]; ["Aux.$i" for i in 1:dimension]; "KS"]
n_cols = length(setting_cols) + length(result_cols)
local_results = DataFrame([Vector{Any}() for _ in 1:n_cols], [setting_cols; result_cols])

# loop over dimensions
for (i_dist, targ) in enumerate(targets)
	if rank == 0
		println("Distance: $(dists[i_dist])")
	end

	## Create auxiliary samplers
	# start by setting seed, since the ASMC auxiliaries involve random number generation
	Random.seed!(i_dist)
  samplers = [Discrete_sampler(), ASMC_post_sampler(targ, log_target), ASMC_all_sampler(targ, log_target)]

	for (i_s, s) in enumerate(samplers)
		if rank == 0
			println(" Sampler: $(string(s))")
		end
		# create empty DataFrame to store iterations and runtime for each simulation
		for (i_M, M) in enumerate(M_vec)
			if rank == 0
				println("  M: $M")
			end

			K = 1

			# set base seed for all reps so that each simulation has a unique seed
			seed_ind = length(dists) + (i_M-1)*reps + (i_s-1)*length(M_vec)*reps + (i_dist-1)*length(samplers)*length(M_vec)*reps

			for id in local_run_ids
				results = ATM_CW(t_max, M, K, init, s, targ, log_target, Int(seed_ind))
				iters = results.n_iter
				burn_in = ceil(0.5*iters)
				n0 = Int(iters - burn_in)
				D = ksdist(KS_baseline[i_dist], results.X[n0:end,1])
				prop_RW = mean.(eachcol(results.accept[n0:end,:] .== 1))
				prop_Aux = mean.(eachcol(results.accept[n0:end,:] .== 2))
				push!(local_results, [id; string(s); M; dists[i_dist]; iters; burn_in; prop_RW; prop_Aux; D])
				GC.gc()
			end
		end
	end
end

println("Saving results from processor $rank to CSV.")
CSV.write("$(res_dir)/out$rank.csv", local_results)
MPI.Barrier(comm)
