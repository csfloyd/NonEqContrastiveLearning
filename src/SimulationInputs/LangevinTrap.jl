# Langevin + KDE reconstruction of p(x,t) with same λ/k learning as overdamped FP.
#
# Usage: julia run_langevin_trap.jl <input_file> <output_dir>

using FileIO
using Random

const _SRC = dirname(@__DIR__)
include(joinpath(_SRC, "Misc.jl"))
using .Misc
include(joinpath(@__DIR__, "TrapNoneqLib.jl"))
using .TrapNoneqLib

args = Base.ARGS
inputFile = string(args[1])
outputDir = string(args[2])

defaultParams = Dict{String, Any}(
    "l" => 1.0,
    "τ" => 1.0,
    "tMax" => 2.5,
    "rMax" => 75.0,
    "lMax" => 2.5,
    "dr" => 0.2,
    "dt" => 1e-2,
    "dtScale" => 1e-1,
    "potType" => 1.0,          # float code: 0=Morse, 1=harmonic
    "k" => 1.0,
    "ϵk" => 0,
    "ϵλ" => 0.5,
    "η" => 5e-3,
    "nSteps" => 5 * 1000.0,        # rounded to Int (stored as float for ParseInput)
    "stepStride" => 25.0,      # rounded to Int
    "timeStride" => 1.0,     # rounded to Int
    "kInit" => 1.0,
    "N_samp" => 5000.0,        # rounded to Int (particle count)
    "kde_bw" => 0.2,           # 0 = Silverman bandwidth; else bandwidth as float (not “off” vs “on”)
    "reflecting" => 1.0,       # float code: 0=clamp boundaries, 1=reflecting boundaries
    "lambdaProtocol" => 0.0,   # float code: 0=sine+ϵλ, 1=linear, 2=jump_plateau
    "lambdaUpdate" => 0.0,     # float code: 0=standard, 1=convolved (harmonic only for conv)
    "kKernel" => 1.0,          # real scalar (kernel decay), not a 0/1 flag
    "freezeEndpoints" => 0.0,  # float code: 0=false, 1=freeze λ at endpoints
    "reluK" => 0.0,            # float code: 0=off, 1=relu k after update when ϵk≠0
    "seed" => 0.0,             # 0 = no Random.seed!; else seed with Int(round(seed))
)

parameters = deepcopy(defaultParams)
inputParams = Misc.ParseInput(inputFile)
for p in keys(inputParams)
    parameters[p] = inputParams[p]
end

seed = Int(round(parameters["seed"]))
if seed != 0
    Random.seed!(seed)
end

l = parameters["l"]
τ = parameters["τ"]
tMax = parameters["tMax"] / τ
rMax = parameters["rMax"] / l
lMax = parameters["lMax"] / l
dr = parameters["dr"] / l
dt = parameters["dt"] / τ
dtScale = parameters["dtScale"]
pot = Int(round(parameters["potType"])) == 1 ? "har" : "mor"

n_samp_raw = parameters["N_samp"]
use_fp = false
N_samp = 0
if n_samp_raw isa AbstractString
    n_samp_token = uppercase(strip(n_samp_raw))
    if n_samp_token == "FP"
        use_fp = true
    else
        n_samp_val = tryparse(Float64, n_samp_raw)
        n_samp_val === nothing && error("Invalid N_samp value: $n_samp_raw. Use a number or \"FP\".")
        N_samp = Int(round(n_samp_val))
    end
else
    N_samp = Int(round(n_samp_raw))
end

dtEff = use_fp ? dt * dtScale : dt

D = 1.0
kBT = 1.0
μ = D / kBT
neu = false
De = 1.0
c = 1e4
kw = 1 / 25

tDomain = collect(0:dtEff:tMax)
rDomain = collect(0:dr:(rMax-dr))

r0 = rMax / 2 - lMax / 2
ϵλ = parameters["ϵλ"] / l
k = parameters["k"]
ϵk = parameters["ϵk"]
kStFunc(t) = ϵk * sin(t * 2 * pi / tMax) + k
kStFunc(t) = ϵk * cos(t * 6 * pi / tMax) + k
kStTraj = kStFunc.(tDomain)

λ_prot = Int(round(get(parameters, "lambdaProtocol", 0.0)))
if λ_prot == 1
    λStTraj = lambda_st_linear(tDomain, r0, r0 + lMax)
elseif λ_prot == 2
    λStTraj = lambda_st_jump_plateau(tDomain, r0, r0 + lMax, tMax)
else
    λStFunc(t) = lMax * t / tMax + ϵλ * sin(t * 2 * pi / tMax) + r0
    λStTraj = λStFunc.(tDomain)
end

η = parameters["η"] / l^2
nSteps = Int(round(parameters["nSteps"]))
stepStride = Int(round(parameters["stepStride"]))
timeStride = Int(round(parameters["timeStride"]))
λInit = deepcopy(r0)
kInit = deepcopy(k)

bw = parameters["kde_bw"] > 0 ? Float64(parameters["kde_bw"]) : nothing
reflecting = parameters["reflecting"] != 0.0

use_conv = Int(round(get(parameters, "lambdaUpdate", 0.0))) == 1
kKernel = Float64(parameters["kKernel"])
freeze_endpoints = get(parameters, "freezeEndpoints", 0.0) != 0.0
use_relu_k = get(parameters, "reluK", 0.0) != 0.0
relu_scalar(x) = x <= 0 ? 0.0 : x
timeStrideEff = use_fp ? max(1, Int(round(timeStride / dtScale))) : timeStride

if pot == "har"
    pInit = pEq(rDomain, λStTraj[1], kStTraj[1], kBT)
else
    pInit = pEq(rDomain, λStTraj[1], kw, kBT)
    tDomainEq = collect(0:dtEff:(10 * tMax)) .* τ ./ 0.1
    pEqTraj = GeneratepTrajectoryMorse(
        rDomain,
        tDomainEq,
        pInit,
        [λStTraj[1] for _ in 1:length(tDomainEq)],
        [kStTraj[1] for _ in 1:length(tDomainEq)],
        De,
        kw,
        dr,
        dtEff * τ / 0.1,
        D,
        μ,
        c,
        true,
    )
    pInit = deepcopy(pEqTraj[end])
end

mode_label = use_fp ? "FP" : "Langevin"
nsamp_label = use_fp ? "FP" : string(N_samp)
println("=== Langevin input (pot=$pot): teacher trajectory, mode=$mode_label, N_samp=$nsamp_label ===")
if use_fp
    if pot == "har"
        @time pStTraj = GeneratepTrajectory(rDomain, tDomain, pInit, λStTraj, kStTraj, dr, dtEff, D, μ, neu)
    else
        @time pStTraj = GeneratepTrajectoryMorse(rDomain, tDomain, pInit, λStTraj, kStTraj, De, kw, dr, dtEff, D, μ, c, neu)
    end
else
    if pot == "har"
        @time pStTraj = GeneratepTrajectoryLangevin(
            rDomain,
            tDomain,
            pInit,
            λStTraj,
            kStTraj,
            dr,
            dtEff,
            D,
            μ,
            N_samp;
            bw = bw,
            neu = neu,
            reflecting = reflecting,
        )
    else
        @time pStTraj = GeneratepTrajectoryMorseLangevin(
            rDomain,
            tDomain,
            pInit,
            λStTraj,
            kStTraj,
            De,
            kw,
            dr,
            dtEff,
            D,
            μ,
            N_samp;
            c = c,
            bw = bw,
            neu = neu,
            reflecting = reflecting,
        )
    end
end

λTrajList = []
kTrajList = []
pTrajList = []

λTraj = [λInit for _ in 1:length(pStTraj)]
kTraj = [kInit for _ in 1:length(pStTraj)]
pInitL = deepcopy(pInit)

@time for i in 1:nSteps
    if i % 100 == 0
        GC.gc()
    end

    if pot == "har"
        if use_fp
            pTraj = GeneratepTrajectory(rDomain, tDomain, pInitL, λTraj, kTraj, dr, dtEff, D, μ, neu)
        else
            pTraj = GeneratepTrajectoryLangevin(
                rDomain,
                tDomain,
                pInitL,
                λTraj,
                kTraj,
                dr,
                dtEff,
                D,
                μ,
                N_samp;
                bw = bw,
                neu = neu,
                reflecting = reflecting,
            )
        end
        if use_conv
            UpdateλTrajConvolved!(pTraj, pStTraj, λTraj, kTraj, rDomain, dr, dtEff, η, kKernel; freeze_endpoints = freeze_endpoints)
        else
            UpdateλTraj!(pTraj, pStTraj, λTraj, kTraj, rDomain, dr, η; freeze_endpoints = freeze_endpoints)
        end
        if ϵk != 0
            UpdatekTraj!(pTraj, pStTraj, λTraj, kTraj, rDomain, dr, η)
            if use_relu_k
                for t in eachindex(kTraj)
                    kTraj[t] = relu_scalar(kTraj[t])
                end
            end
        end
    else
        if use_fp
            pTraj = GeneratepTrajectoryMorse(rDomain, tDomain, pInitL, λTraj, kTraj, De, kw, dr, dtEff, D, μ, c, neu)
        else
            pTraj = GeneratepTrajectoryMorseLangevin(
                rDomain,
                tDomain,
                pInitL,
                λTraj,
                kTraj,
                De,
                kw,
                dr,
                dtEff,
                D,
                μ,
                N_samp;
                c = c,
                bw = bw,
                neu = neu,
                reflecting = reflecting,
            )
        end
        if use_conv
            @warn "lambdaUpdate=convolved is only implemented for harmonic λ gradient; using standard Morse λ update."
        end
        UpdateλTrajMorse!(pTraj, pStTraj, λTraj, kTraj, De, kw, rDomain, dr, η, c; freeze_endpoints = freeze_endpoints)
    end

    if (i == 1) || (i % stepStride == 0)
        GC.gc()
        push!(λTrajList, deepcopy(λTraj[1:timeStrideEff:end]))
        push!(kTrajList, deepcopy(kTraj[1:timeStrideEff:end]))
        push!(pTrajList, deepcopy(pTraj[1:timeStrideEff:end]))
    end
end

objName = "SavedData"
pathName = outputDir * objName * ".jld2"

@time save(
    pathName,
    "parameters",
    parameters,
    "pStTraj",
    pStTraj[1:timeStrideEff:end],
    "λStTraj",
    λStTraj[1:timeStrideEff:end],
    "kStTraj",
    kStTraj[1:timeStrideEff:end],
    "pTrajList",
    pTrajList,
    "λTrajList",
    λTrajList,
    "kTrajList",
    kTrajList,
    "dynamics",
    "langevin",
)

println("Done saving results to ", pathName)
