module Training

    include("SharedStructs.jl")
    using .SharedStructs

    include("MathFunctions.jl")
    using .MathFunctions

    using Interpolations

    include("BerisEdwards.jl")
    include("Analysis.jl")
    include("Misc.jl")

    ########################################################################################
    #
    #                               Defect agents
    #
    ########################################################################################

    abstract type ActivityCoefficients end

    mutable struct ActivityCoefficientsQuad <: ActivityCoefficients
        r0x::Real
        r0y::Real
        c0::Real
        cx::Real
        cy::Real 
        cxx::Real 
        cyy::Real
        theta::Real 
        cutoff::Real
        width::Real
        label::String
        function ActivityCoefficientsQuad() 
            return new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "quad")
        end
    end

    mutable struct ActivityCoefficientsSin <: ActivityCoefficients
        r0x::Real
        r0y::Real
        c0::Real
        m::Real
        theta::Real 
        cutoff::Real
        width::Real
        label::String
        function ActivityCoefficientsSin() 
            return new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "sin")
        end
    end

    mutable struct DefectAgent
        Sign::Bool # true = plus half, false = minus half
        Label::String
        Position::Array{Real}
        Orientation::Real # angle of polarization
        tweezerType::String
        activityCoefficients::ActivityCoefficients
        function DefectAgent(Sign, Label, Position, Orientation, tweezerType = "quad")
            if tweezerType == "quad"
                return new(Sign, Label, Position, Orientation, "quad", ActivityCoefficientsQuad()) 
            elseif tweezerType == "sin"
                return new(Sign, Label, Position, Orientation, "sin", ActivityCoefficientsSin()) 
            end
        end
    end

    mutable struct AgentHandler
        PlusDefects::AbstractVector
        MinusDefects::AbstractVector
        PlusCount::Int # use to give unique ID's
        MinusCount::Int # use to give unique ID's
        tweezerType::String 
 
        function AgentHandler(grid, nematicSoA, bcx, bcy, tweezerType = "quad")

            (XFunc, YFunc) = GetNematicDivergenceInterp(grid, nematicSoA, bcx, bcy)
            (XFuncM, YFuncM) = GetNematicDivergenceInterp(grid, MirrorNematic(nematicSoA), bcx, bcy)

            (xsp, ysp, xsm, ysm) = Analysis.GetNematicDefects(grid, nematicSoA)
            numP = length(xsp)
            numM = length(xsm)

            PlusDefects = []
            for n = 1:numP 
                ex = XFunc(xsp[n], ysp[n])
                ey = YFunc(xsp[n], ysp[n])
                angle = Analysis.thetaFromPVec([ex,ey]) 
                push!(PlusDefects, DefectAgent(true, "P"*string(n), [xsp[n], ysp[n]], angle, tweezerType))
            end 

            MinusDefects = []
            for n = 1:numM 
                ex = XFuncM(xsm[n], ysm[n])
                ey = YFuncM(xsm[n], ysm[n])
                angle =  mod(- Analysis.thetaFromPVec([ex,ey]) / 3, 2*pi/3)
                push!(MinusDefects, DefectAgent(false, "M"*string(n), [xsm[n], ysm[n]], angle, tweezerType))
            end 

            return new(PlusDefects, MinusDefects, length(PlusDefects), length(MinusDefects), tweezerType)
        end
    end

    function GetMinimumDistance(posA, posList)
        distList = [VectorNorm2D(posList[t] .- posA) for t in 1:length(posList)]
        return findmin(distList)[2] # returns index of posList closest to posA
    end

    function MirrorNematic(nematicSoA)

        newNematicSoA = deepcopy(nematicSoA)
        newNematicSoA.XYValues .*= -1.0
        newNematicSoA.YXValues .*= -1.0
        return newNematicSoA
    end

    function GetNematicDivergenceInterp(grid, nematicSoA, bcx, bcy)

        bcDerivX = BCDerivDict[bcx]
        bcDerivY = BCDerivDict[bcy]

        divQSoA = DivTensorOnSoA2D(grid, nematicSoA, bcDerivX, bcDerivY)
        NormalizeVectorSoA!(divQSoA)

        # interpolate the divergence field 
        xObservables = 0:1:(grid.Nx+1)
        yObservables = 0:1:(grid.Ny+1)
        obs = (xObservables, yObservables)
        XFunc = interpolate(obs, ExpandForInterpolation(divQSoA.XValues), Gridded(Linear()))
        YFunc = interpolate(obs, ExpandForInterpolation(divQSoA.YValues), Gridded(Linear()))

        return (XFunc, YFunc)
    end

    function UpdateAgentHandler!(grid, nematicSoA, agentHandler, bcx, bcy)

        (xsp, ysp, xsm, ysm) = Analysis.GetNematicDefects(grid, nematicSoA)
        numP = length(xsp)
        numM = length(xsm)

        newPlusPosList = [[xsp[n], ysp[n]] for n in 1:length(xsp)]
        newMinusPosList = [[xsm[n], ysm[n]] for n in 1:length(xsm)]

        plusPosList = [agentHandler.PlusDefects[n].Position for n in 1:length(agentHandler.PlusDefects)]
        minusPosList = [agentHandler.MinusDefects[n].Position for n in 1:length(agentHandler.MinusDefects)]

        ### assign positions
        if numP == length(plusPosList) # update the positive defects
            for n in 1:numP 
                pos = newPlusPosList[n]
                ind = GetMinimumDistance(pos, plusPosList)
                agentHandler.PlusDefects[ind].Position .= pos 
            end 
        
        elseif numP < length(plusPosList) # delete plus defects from the agentHandler
            visitedInds = []
            for n in 1:numP 
                pos = newPlusPosList[n]
                ind = GetMinimumDistance(pos, plusPosList)
                agentHandler.PlusDefects[ind].Position .= pos 
                push!(visitedInds, ind)
            end 
            removeInds = []
            for n in 1:length(agentHandler.PlusDefects)
                if !(n in visitedInds)
                    push!(removeInds, n)
                end 
            end 
            deleteat!(agentHandler.PlusDefects, removeInds)

        else # add plus defects to the agentHandler
            visitedInds = []
            for n in 1:length(plusPosList)
                pos = plusPosList[n] 
                ind = GetMinimumDistance(pos, newPlusPosList)
                agentHandler.PlusDefects[n].Position .= newPlusPosList[n] 
                push!(visitedInds, ind)
            end
            for n in 1:length(newPlusPosList)
                if !(n in visitedInds)
                    agentHandler.PlusCount += 1
                    # initialize with 0.0 angle - will be updated later
                    push!(agentHandler.PlusDefects, DefectAgent(true, "P"*string(agentHandler.PlusCount), newPlusPosList[n], 0.0))
                end 
            end
        end

        if numM == length(minusPosList) # update the minus defects
            for n in 1:numM 
                pos = newMinusPosList[n]
                ind = GetMinimumDistance(pos, minusPosList)
                agentHandler.MinusDefects[ind].Position .= pos 
            end 

        elseif numM < length(minusPosList) # delete minus defects from the agentHandler
            visitedInds = []
            for n in 1:numM 
                pos = newMinusPosList[n]
                ind = GetMinimumDistance(pos, minusPosList)
                agentHandler.MinusDefects[ind].Position .= pos 
                push!(visitedInds, ind)
            end 
            removeInds = []
            for n in 1:length(agentHandler.MinusDefects)
                if !(n in visitedInds)
                    push!(removeInds, n)
                end 
            end 
            deleteat!(agentHandler.MinusDefects, removeInds)
        else # add minus defects to the agentHandler
            visitedInds = []
            for n in 1:length(minusPosList)
                pos = minusPosList[n] 
                ind = GetMinimumDistance(pos, newMinusPosList)
                agentHandler.MinusDefects[n].Position .= newMinusPosList[n] 
                push!(visitedInds, ind)
            end
            for n in 1:length(newMinusPosList)
                if !(n in visitedInds)
                    agentHandler.MinusCount += 1
                    # initialize with 0.0 angle - will be updated later
                    push!(agentHandler.MinusDefects, DefectAgent(false, "M"*string(agentHandler.MinusCount), newMinusPosList[n], 0.0))
                end 
            end
        end

        ### assign orientations
        (XFunc, YFunc) = GetNematicDivergenceInterp(grid, nematicSoA, bcx, bcy)
        (XFuncM, YFuncM) = GetNematicDivergenceInterp(grid, MirrorNematic(nematicSoA), bcx, bcy)

        for n in 1:length(agentHandler.PlusDefects)
            ex = XFunc(agentHandler.PlusDefects[n].Position...)
            ey = YFunc(agentHandler.PlusDefects[n].Position...)
            angle = Analysis.thetaFromPVec([ex,ey]) 
            agentHandler.PlusDefects[n].Orientation = angle 
        end

        for n in 1:length(agentHandler.MinusDefects)
            ex = XFuncM(agentHandler.MinusDefects[n].Position...)
            ey = YFuncM(agentHandler.MinusDefects[n].Position...)
            angle =  mod(- Analysis.thetaFromPVec([ex,ey]) / 3, 2*pi/3)
            agentHandler.MinusDefects[n].Orientation = angle 
        end

    end 

    function UpdateActivityCoefficientsPosition!(grid, parameters, activityCoefficients, r0x, r0y)  # works for both types
        if parameters["bcBE_X"] == "pbc"
            activityCoefficients.r0x = mod1(r0x, grid.Nx)
        else 
            activityCoefficients.r0x = r0x 
        end
        if parameters["bcBE_Y"] == "pbc"
            activityCoefficients.r0y = mod1(r0y, grid.Ny)
        else 
            activityCoefficients.r0y = r0y
        end
    end

    function UpdateActivityCoefficients!(activityCoefficients, args...)
        if activityCoefficients.label == "quad"
            UpdateActivityCoefficientsQuad!(activityCoefficients, args...)
        elseif activityCoefficients.label == "sin"
            UpdateActivityCoefficientsSin!(activityCoefficients, args...)
        end
    end
            
    function UpdateActivityCoefficientsQuad!(activityCoefficients, c0, cx, cy, cxx, cyy, theta, cutoff, width)
        activityCoefficients.c0 = c0
        activityCoefficients.cx = cx
        activityCoefficients.cy = cy
        activityCoefficients.cxx = cxx
        activityCoefficients.cyy = cyy
        activityCoefficients.theta = theta
        activityCoefficients.cutoff = cutoff
        activityCoefficients.width = width
    end

    function UpdateActivityCoefficientsSin!(activityCoefficients, c0, m, theta, cutoff, width)
        activityCoefficients.c0 = c0
        activityCoefficients.m = m
        activityCoefficients.theta = theta
        activityCoefficients.cutoff = cutoff
        activityCoefficients.width = width
    end

    function BasisCoefficients(activityCoefficients) 
        c = cos(activityCoefficients.theta)
        s = sin(activityCoefficients.theta)
        cxN = activityCoefficients.cx * c + activityCoefficients.cy * s
        cyN = activityCoefficients.cy * c - activityCoefficients.cx * s
        cxxN = activityCoefficients.cxx * c^2 + activityCoefficients.cyy * s^2 
        cyyN = activityCoefficients.cxx * s^2 + activityCoefficients.cyy * c^2
        cxyN = 2 * c * s * (activityCoefficients.cyy - activityCoefficients.cxx)

        return (cxN, cyN, cxxN, cyyN, cxyN)
    end 

    @inline TanhBump(x::Real, width::Real, cutoff::Real) = 0.5 * (1.0 -tanh((x - cutoff) / width))

    function ActivityFromCoefficientsQuad(grid, offSets, xOffs, yOffs, activityCoefficients, cxN, cyN, cxxN, cyyN, cxyN, tFac = 5)
        rMag = sqrt.(xOffs.^2 .+ yOffs.^2)
        cutOffFac = zeros(size(rMag))
        thresh =  activityCoefficients.cutoff + tFac * activityCoefficients.width
        width = activityCoefficients.width
        cutoff = activityCoefficients.cutoff
        @inline for j in 1:grid.Ny, i in 1:grid.Nx
            if rMag[i,j] < thresh
                cutOffFac[i,j] = TanhBump(rMag[i,j], width, cutoff) 
            end
        end
        ret = cutOffFac .* (activityCoefficients.c0 .+ cxN .* xOffs .+ cyN .* yOffs .+ cxyN .* xOffs .* yOffs .+ cxxN .* xOffs.^2 .+ cyyN .* yOffs.^2)
    
        for o = 1:length(offSets)
            xOffsN = xOffs .+ offSets[o][1]
            yOffsN = yOffs .+ offSets[o][2]
            rMagN = sqrt.(xOffsN.^2 .+ yOffsN.^2)
            cutOffFac .= 0.0
            @inline for j in 1:grid.Ny, i in 1:grid.Nx
                if rMagN[i,j] < thresh
                    cutOffFac[i,j] = TanhBump(rMagN[i,j], width, cutoff)
                end
            end
            ret .+= cutOffFac .* (activityCoefficients.c0 .+ cxN .* xOffsN .+ cyN .* yOffsN .+ cxyN .* xOffsN .* yOffsN .+ cxxN .* xOffsN.^2 .+ cyyN .* yOffsN.^2)
    
        end
    
        return ret
    end

    function ActivityFromCoefficientsSin(grid, offSets, xOffs, yOffs, activityCoefficients, tFac = 5)
        eps = 1e-6
        rMag = sqrt.(xOffs.^2 .+ yOffs.^2)
        cutOffFac = zeros(size(rMag))
        thresh = activityCoefficients.cutoff + tFac * activityCoefficients.width
        width = activityCoefficients.width
        cutoff = activityCoefficients.cutoff
        @inline for j in 1:grid.Ny, i in 1:grid.Nx
            if rMag[i,j] < thresh
                cutOffFac[i,j] = TanhBump(rMag[i,j], width, cutoff) 
            end
        end
        xOffs .+= eps 
        yOffs .+= eps
        thetas = [atan(yOffs[i,j], xOffs[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny] .- activityCoefficients.theta
        ret = cutOffFac .* activityCoefficients.c0 .* 0.5 .* (cos.(activityCoefficients.m .* thetas) .+ 1)
    
        for o = 1:length(offSets)
            xOffsN = xOffs .+ offSets[o][1] .+ eps
            yOffsN = yOffs .+ offSets[o][2] .+ eps
            rMagN = sqrt.(xOffsN.^2 .+ yOffsN.^2)
            cutOffFac .= 0.0
            @inline for j in 1:grid.Ny, i in 1:grid.Nx
                if rMagN[i,j] < thresh
                    cutOffFac[i,j] = TanhBump(rMagN[i,j], width, cutoff)
                end
            end
            thetas = [atan(yOffsN[i,j], xOffsN[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny] .- activityCoefficients.theta
            ret .+= cutOffFac .* activityCoefficients.c0 .* 0.5 .* (cos.(activityCoefficients.m .* thetas) .+ 1)
        end

        return ret
    end
    
    function SetActivityFieldFromAgents!(grid, activityField, agentHandler, bcBE_X, bcBE_Y, snapped = true)
        activityField.Values .= 0.0
    
        if (bcBE_X == "pbc") && (bcBE_Y == "pbc")
            offSets = ([grid.Nx, 0], [-grid.Nx, 0], [0, grid.Ny], [0, -grid.Ny])
        elseif bcBE_X == "pbc" 
            offSets = ([grid.Nx, 0], [-grid.Nx, 0])
        elseif bcBE_Y == "pbc" 
            offSets = ([0, grid.Ny], [0, -grid.Ny])
        else 
            offSets = ()
        end
    
        eps = 1.0e-6
        xOffs = similar(activityField.Values, Float64)
        yOffs = similar(activityField.Values, Float64)
    
        for n = 1:length(agentHandler.PlusDefects)
            if snapped 
                xOffs .= repeat(collect(1:grid.Nx) .- agentHandler.PlusDefects[n].Position[1] .+ eps, 1, grid.Ny)
                yOffs .= repeat(collect(1:grid.Nx) .- agentHandler.PlusDefects[n].Position[2] .+ eps, 1, grid.Nx)'
            else 
                xOffs .= repeat(collect(1:grid.Nx) .- agentHandler.PlusDefects[n].activityCoefficients.r0x .+ eps, 1, grid.Ny)
                yOffs .= repeat(collect(1:grid.Ny) .- agentHandler.PlusDefects[n].activityCoefficients.r0y .+ eps, 1, grid.Nx)'
            end
            if agentHandler.tweezerType == "quad"
                (cxN, cyN, cxxN, cyyN, cxyN) = BasisCoefficients(agentHandler.PlusDefects[n].activityCoefficients)
                activityField.Values .+= ActivityFromCoefficientsQuad(grid, offSets, xOffs, yOffs, agentHandler.PlusDefects[n].activityCoefficients, cxN, cyN, cxxN, cyyN, cxyN)
            elseif agentHandler.tweezerType == "sin"
                activityField.Values .+= ActivityFromCoefficientsSin(grid, offSets, xOffs, yOffs, agentHandler.PlusDefects[n].activityCoefficients)
            end
        end  
    
        for n = 1:length(agentHandler.MinusDefects)
            if snapped 
                xOffs .= repeat(collect(1:grid.Nx) .- agentHandler.MinusDefects[n].Position[1] .+ eps, 1, grid.Ny)
                yOffs .= repeat(collect(1:grid.Nx) .- agentHandler.MinusDefects[n].Position[2] .+ eps, 1, grid.Nx)'
            else 
                xOffs .= repeat(collect(1:grid.Nx) .- agentHandler.MinusDefects[n].activityCoefficients.r0x .+ eps, 1, grid.Ny)
                yOffs .= repeat(collect(1:grid.Ny) .- agentHandler.MinusDefects[n].activityCoefficients.r0y .+ eps, 1, grid.Nx)'
            end
            if agentHandler.tweezerType == "quad"
                (cxN, cyN, cxxN, cyyN, cxyN) = BasisCoefficients(agentHandler.MinusDefects[n].activityCoefficients) 
                activityField.Values .+= ActivityFromCoefficientsQuad(grid, offSets, xOffs, yOffs, agentHandler.MinusDefects[n].activityCoefficients, cxN, cyN, cxxN, cyyN, cxyN)
            elseif agentHandler.tweezerType == "sin"
                activityField.Values .+= ActivityFromCoefficientsSin(grid, offSets, xOffs, yOffs, agentHandler.MinusDefects[n].activityCoefficients)
            end
        end  
    end

    ########################################################################################
    #
    #                               Pulling protocol
    #
    ########################################################################################

    struct PullingProtocol
        kLegList::Vector{Any}
        rLegList::Vector{Any}
        function PullingProtocol()
            return new([], [])
        end
    end

    struct kLeg
        k::Real
        tA::Real
        tB::Real
        a::Real
        function kLeg(k, tA, tB, a)
            return new(k, tA, tB, a)
        end
    end

    function AddkLeg(pullingProtocol, kLeg)
        push!(pullingProtocol.kLegList, kLeg)
    end

    function evalkLeg(t, kLeg)
        return kLeg.k * Misc.SmoothBump(t, kLeg.a, kLeg.tA, kLeg.tB)
    end

    function evalk(t, pullingProtocol)
        ret = evalkLeg(t, pullingProtocol.kLegList[1])
        if length(pullingProtocol.kLegList) > 1
            for kLeg in pullingProtocol.kLegList[2:end]
                ret = ret + evalkLeg(t, kLeg)
            end
        end
        return ret
    end

    struct rExtLeg
        rA::Vector{Real}
        rB::Vector{Real}
        tA::Real
        tB::Real
        a::Real
        function rExtLeg(rA, rB, tA, tB, a)
            return new(rA, rB, tA, tB, a)
        end
    end

    struct rCircLeg
        rA::Vector{Real}
        rCent::Vector{Real}
        tA::Real
        tB::Real
        thetaInit::Real
        omega::Real
        radius::Real
        function rCircLeg(rA, rCent, tA, tB, thetaInit, omega)
            return new(rA, rCent, tA, tB, thetaInit, omega, Analysis.Distance(rA, rCent))
        end
    end

    function AddrLeg(pullingProtocol, rLeg)
        push!(pullingProtocol.rLegList, rLeg)
    end

    function evalrLeg(t, rExt::rExtLeg)
        return (rExt.rA .+ (rExt.rB .- rExt.rA) .* ((t - rExt.tA) / (rExt.tB - rExt.tA))) .* Misc.SmoothBump(t, rExt.a, rExt.tA, rExt.tB)
    end

    function evalrLeg(t, rCirc::rCircLeg)
        theta = rCirc.thetaInit + rCirc.omega * ((t - rCirc.tA) / (rCirc.tB - rCirc.tA))
        return rCirc.rCent .+ rCirc.radius .* [cos(theta), sin(theta)] 
    end

    function evalrExt(t, pullingProtocol)
        ret = evalrLeg(t, pullingProtocol.rLegList[1])
        if length(pullingProtocol.rLegList) > 1
            for rLeg in pullingProtocol.rLegList[2:end]
                ret .= ret .+ evalrLeg(t, rLeg)
            end
        end
        return ret
    end



    ########################################################################################
    #
    #                               Initialization functions
    #
    ########################################################################################

    function InitializeDefectPair(grid, PInit, offX, offY, q, dec = false)

        centerX = grid.Nx / 2
        centerY = grid.Ny / 2
        nematicSoA = TensorSoA2D(grid);
        for i=1:grid.Nx, j=1:grid.Ny

            thep = atan(j - centerY - offY - 0.5, i - centerX - offX - 0.5)
            them = atan(j - centerY + offY - 0.5, i - centerX + offX - 0.5)
            theta = 0.5 * (thep - them) + q
            if dec != false
                theta = theta * exp(-((j-centerY)^2  ) / (2*dec^2))# / (dec * sqrt(2*pi))
            end
            nVec = [cos(theta), sin(theta)]

            QTens = BerisEdwards.GetTensorFromDirector(PInit, nVec)
            nematicSoA.XXValues[i,j] = QTens[1,1] 
            nematicSoA.XYValues[i,j] = QTens[1,2] 
            nematicSoA.YXValues[i,j] = QTens[2,1] 
            nematicSoA.YYValues[i,j] = QTens[2,2] 
        end


        return nematicSoA
    end 

    function InitializeDefect(grid, PInit, offX, offY, s, q)

        centerX = grid.Nx / 2
        centerY = grid.Ny / 2
        nematicSoA = TensorSoA2D(grid);
        for i=1:grid.Nx, j=1:grid.Ny

            the = atan(j - centerY - offY - 0.5, i - centerX - offX - 0.5)
            theta = s * 0.5 * the + q
            nVec = [cos(theta), sin(theta)]

            QTens = BerisEdwards.GetTensorFromDirector(PInit, nVec)
            nematicSoA.XXValues[i,j] = QTens[1,1] 
            nematicSoA.XYValues[i,j] = QTens[1,2] 
            nematicSoA.YXValues[i,j] = QTens[2,1] 
            nematicSoA.YYValues[i,j] = QTens[2,2] 
        end


        return nematicSoA
    end 

    function InitializeWave(grid, PInit, ky, kx, off, mag)
        nematicSoA = TensorSoA2D(grid);
        for i=1:grid.Nx, j=1:grid.Ny

            theta = off + mag * (sin(i * 2 * pi * kx / (grid.Nx )) + sin(j * 2 * pi * ky / (grid.Nx )))
            nVec = [cos(theta), sin(theta)]

            QTens = BerisEdwards.GetTensorFromDirector(PInit, nVec)
            nematicSoA.XXValues[i,j] = QTens[1,1] 
            nematicSoA.XYValues[i,j] = QTens[1,2] 
            nematicSoA.YXValues[i,j] = QTens[2,1] 
            nematicSoA.YYValues[i,j] = QTens[2,2] 
        end
        return nematicSoA
    end 


    function GenerateTrajectoryX(grid, parameters, nematicSoA, v, tMax)
        nematicArray = [deepcopy(nematicSoA)]
        fldg = BerisEdwards.FreeEnergy(grid, nematicSoA, parameters["A0BE"], parameters["UBE"], parameters["LBE"], 3, parameters["bcBE_X"], parameters["bcBE_Y"]) 
        fldgArray = [deepcopy(fldg)]

        # interpolate the target functions
        xObservables = 0:1:(grid.Nx+1)
        yObservables = 0:1:(grid.Ny+1)
        obs = (xObservables, yObservables)

        XXFunc = interpolate(obs, ExpandForInterpolation(nematicSoA.XXValues), Gridded(Linear()))
        XYFunc = interpolate(obs, ExpandForInterpolation(nematicSoA.XYValues), Gridded(Linear()))
        YXFunc = interpolate(obs, ExpandForInterpolation(nematicSoA.YXValues), Gridded(Linear()))
        YYFunc = interpolate(obs, ExpandForInterpolation(nematicSoA.YYValues), Gridded(Linear()))
        fldgFunc = interpolate(obs, ExpandForInterpolation(fldg.Values), Gridded(Linear()))
        
        for t in 1:(tMax - 1)
            newNematicSoA = deepcopy(nematicSoA)
            newfldg = deepcopy(fldg)
            for i=1:grid.Nx, j=1:grid.Ny
                newI = mod1(i - v * t, grid.Nx)
                newNematicSoA.XXValues[i,j] = XXFunc(newI,j)
                newNematicSoA.XYValues[i,j] = XYFunc(newI,j)
                newNematicSoA.YXValues[i,j] = YXFunc(newI,j)
                newNematicSoA.YYValues[i,j] = YYFunc(newI,j)

                newfldg.Values[i,j] = fldgFunc(newI,j)
            end
            push!(nematicArray, newNematicSoA)
            push!(fldgArray, newfldg)
        end
        return (nematicArray, fldgArray)
    end 

    ########################################################################################
    #
    #                               Activity training protocols
    #
    ########################################################################################

    struct TrainingParams
        beta::Real
        gamma::Real
        function TrainingParams(beta, gamma)
            return new(beta, gamma)
        end
    end

    function GetFldgArray(grid, parameters, nematicArray)
        fldgArray = []
        for t in 1:length(nematicArray)
            fldg = BerisEdwards.FreeEnergy(grid, nematicArray[t], parameters["A0BE"], parameters["UBE"], parameters["LBE"], 3, parameters["bcBE_X"], parameters["bcBE_Y"]) 
            push!(fldgArray, fldg)
        end 
        return fldgArray
    end

    function NematicDerivative(grid, nematicArray, t)
        if (t > 1) && (t < length(nematicArray))
            ret = SubtractTensorSoA2D(grid, nematicArray[t+1], nematicArray[t-1])
            MultiplyTensorSoA2D!(ret, 1/2)
        else 
            ret = TensorSoA2D(grid)
        end 
        return ret 
    end

    function GetScreenArrays(grid, parameters, agentHandlerArray)

        screenArrayPlus = []
        screenArrayMinus = []

        sR = parameters["screenRadius"]
        sW = parameters["screenWidth"]

        for i = 1:parameters["nSteps"]
            sPSoA = ScalarSoA2D(grid)
            sMSoA = ScalarSoA2D(grid)
            plusPos = agentHandlerArray[i].PlusDefects[1].Position
            minPos = agentHandlerArray[i].MinusDefects[1].Position
            for j = 1:grid.Ny, i = 1:grid.Nx
                rP = sqrt((i - plusPos[1])^2 + (j - plusPos[2])^2)
                rM = sqrt((i - minPos[1])^2 + (j - minPos[2])^2)
                sPSoA.Values[i,j] = TanhBump(rP, sW, sR)
                #sMSoA.Values[i,j] = parameters["mFac"] * TanhBump(rM, sW, sR)
                sMSoA.Values[i,j] = TanhBump(rM, sW, sR)
            end 
            push!(screenArrayPlus, sPSoA)
            push!(screenArrayMinus, sMSoA)
        end

        return (screenArrayPlus, screenArrayMinus)
    end 
        
    function TrainingStep!(activityArray, fldgArray, targetFldgArray, parameters, weighting = false, traceArray = nothing,  screenArray = [], threshArray = [])
        for t = 1:length(activityArray)
            if weighting
                weight = traceArray[t].Values
            else
                weight = 1.0
            end

            if length(screenArray) != 0
                screen = screenArray[t].Values
            else 
                screen = 1.0
            end 

            if length(threshArray) != 0
                thresh = threshArray[t].Values
            else 
                thresh = 1.0
            end 

            if sum(abs.(activityArray[t].Values)) > 150
                thresh = 0.0
            end

            activityArray[t].Values .+= thresh .* screen .* weight .* parameters["beta"] .* (fldgArray[t].Values .- targetFldgArray[t].Values)

        end
    end

    function GetThreshArray(grid, agentHandlerArray, targetAgentHandlerArray, thresh)
        threshArray = []
        if thresh != 0
            for t = 1:length(agentHandlerArray)
                if length(agentHandlerArray[t].MinusDefects) == 1
                    dist = agentHandlerArray[t].MinusDefects[1].Position .- targetAgentHandlerArray[t].MinusDefects[1].Position
                else 
                    dist = 0.0
                end 
                d = sqrt(sum(dist .* dist))
                val = Misc.SmoothBump(d, 0.0001, 1.3, thresh)
                push!(threshArray, ScalarSoA2D(grid, val))
            end 
        end 
        return threshArray 
    end


    function WeightingWindow(fldg, parameters)
        dF = fldg.Values .- BerisEdwards.GetEqFldg(parameters["A0BE"], parameters["UBE"])
        return dF ./ 0.01 #maximum(dF)
    end

    function UpdateElligibilityTrace!(traceArray, fldgArray, parameters)
        for t in 1:length(fldgArray)
            fhat = WeightingWindow(fldgArray[t], parameters)
            traceArray[t].Values .= parameters["betaEl"] .* traceArray[t].Values .+ fhat
        end
    end

    function TrainingStepCurv!(activityArray, fldgArray, targetFldgArray, parameters, traceArray = [], screenArray = [])
        for t = 1:length(fldgArray)
            dF = - (fldgArray[t].Values .- targetFldgArray[t].Values)
            bcDerivX = BCDerivDict[parameters["bcBE_X"]]
            bcDerivY = BCDerivDict[parameters["bcBE_Y"]]
            dFCurv = (bcDerivX(dF, FiniteSecondDifferenceX) .+ bcDerivY(dF, FiniteSecondDifferenceY)) ./ (parameters["dx"])^2
            if length(traceArray) != 0
                trace = traceArray[t].Values
            else
                trace = 1.0
            end

            if length(screenArray) != 0
                screen = screenArray[t].Values
            else 
                screen = 1.0
            end 

            activityArray[t].Values .+= screen .* trace .* parameters["beta"] .* dFCurv
        end
    end

    function TrainingStepPlusTargetDot!(grid, targetAgentHandlerArray, activityArray, fldgArray, targetFldgArray, nematicArray, parameters, traceArray = [], screenArray = [])
        for t = 1:length(fldgArray)
            try

                agentHandler = Training.AgentHandler(grid, nematicArray[t], parameters["bcBE_X"], parameters["bcBE_Y"])
                targetplusu = [cos(targetAgentHandlerArray[t].PlusDefects[1].Orientation), sin(targetAgentHandlerArray[t].PlusDefects[1].Orientation)]

                dF = (fldgArray[t].Values .- targetFldgArray[t].Values)
                bcDerivX = BCDerivDict[parameters["bcBE_X"]]
                bcDerivY = BCDerivDict[parameters["bcBE_Y"]]
                
                gradFx = bcDerivX(dF, FiniteDifferenceX) ./ (2 * parameters["dx"])
                gradFy = bcDerivY(dF, FiniteDifferenceY) ./ (2 * parameters["dx"])

                cross = (targetplusu[1] .* gradFx .+  targetplusu[2] .* gradFy)
         
                if length(traceArray) != 0
                    trace = traceArray[t].Values
                else
                    trace = 1.0
                end

                if length(screenArray) != 0
                    screen = screenArray[t].Values
                else 
                    screen = 1.0
                end 

                activityArray[t].Values .+= screen .* trace .* parameters["beta"] .* cross
            catch 
            end
        end
    end

    # function TrainingStepPlusCross!(grid, activityArray, fldgArray, targetFldgArray, nematicArray, parameters, weighting = false, traceArray = nothing)
    #     for t = 1:length(fldgArray)
    #         try
    #             agentHandler = Training.AgentHandler(grid, nematicArray[t], parameters["bcBE_X"], parameters["bcBE_Y"])
    #             plusu = [cos(agentHandler.PlusDefects[1].Orientation), sin(agentHandler.PlusDefects[1].Orientation)]

    #             dF = (fldgArray[t].Values .- targetFldgArray[t].Values)
    #             bcDerivX = BCDerivDict[parameters["bcBE_X"]]
    #             bcDerivY = BCDerivDict[parameters["bcBE_Y"]]
                
    #             gradFx = bcDerivX(dF, FiniteDifferenceX) ./ (2 * parameters["dx"])
    #             gradFy = bcDerivY(dF, FiniteDifferenceY) ./ (2 * parameters["dx"])

    #             cross = (plusu[1] .* gradFy .- plusu[2] .* gradFx)

    #             if weighting
    #                 weight = traceArray[t].Values
    #             else
    #                 weight = 1.0
    #             end
    #             activityArray[t].Values .+= weight .* parameters["beta"] .* cross
    #         catch 
    #         end
    #     end
    # end

    # function TrainingStepPlusSum!(grid, activityArray, fldgArray, targetFldgArray, nematicArray, parameters, weighting = false, traceArray = nothing)
    #     for t = 1:length(fldgArray)
    #         try
    #             dF = (fldgArray[t].Values .- targetFldgArray[t].Values)
    #             bcDerivX = BCDerivDict[parameters["bcBE_X"]]
    #             bcDerivY = BCDerivDict[parameters["bcBE_Y"]]
                
    #             gradFx = bcDerivX(dF, FiniteDifferenceX) ./ (2 * parameters["dx"])
    #             gradFy = bcDerivY(dF, FiniteDifferenceY) ./ (2 * parameters["dx"])

    #             cross = (gradFx .+ gradFy)

    #             if weighting
    #                 weight = traceArray[t].Values
    #             else
    #                 weight = 1.0
    #             end
    #             activityArray[t].Values .+= weight .* parameters["beta"] .* cross
    #         catch 
    #         end
    #     end
    # end

    # function TrainingStepPlusRot!(grid, rot, activityArray, fldgArray, targetFldgArray, nematicArray, parameters, weighting = false, traceArray = nothing)
    #     for t = 1:length(fldgArray)
    #         try
    #             agentHandler = Training.AgentHandler(grid, nematicArray[t], parameters["bcBE_X"], parameters["bcBE_Y"])
    #             plusu = [cos(agentHandler.PlusDefects[1].Orientation), sin(agentHandler.PlusDefects[1].Orientation)]

    #             rotu = [cos(rot) * plusu[1] - sin(rot) * plusu[2], cos(rot) * plusu[2] + sin(rot) * plusu[1]]

    #             dF = (fldgArray[t].Values .- targetFldgArray[t].Values)
    #             bcDerivX = BCDerivDict[parameters["bcBE_X"]]
    #             bcDerivY = BCDerivDict[parameters["bcBE_Y"]]
                
    #             gradFx = bcDerivX(dF, FiniteDifferenceX) ./ (2 * parameters["dx"])
    #             gradFy = bcDerivY(dF, FiniteDifferenceY) ./ (2 * parameters["dx"])

    #             cross = (rotu[1] .* gradFx .+  rotu[2] .* gradFy)

    #             if weighting
    #                 weight = traceArray[t].Values
    #             else
    #                 weight = 1.0
    #             end
    #             activityArray[t].Values .+= weight .* parameters["beta"] .* cross
    #         catch 
    #         end
    #     end
    # end

    # function TrainingStepGradSq!(activityArray, fldgArray, targetFldgArray, parameters, weighting = false, traceArray = nothing)
    #     for t = 1:length(fldgArray)
    #         bcDerivX = BCDerivDict[parameters["bcBE_X"]]
    #         bcDerivY = BCDerivDict[parameters["bcBE_Y"]]
    #         fgSq = (bcDerivX(fldgArray[t].Values, FiniteDifferenceX) .^2 .+ bcDerivY(fldgArray[t].Values, FiniteDifferenceY) .^2) ./ (2 * parameters["dx"])^2
    #         targetfgSq = (bcDerivX(targetFldgArray[t].Values, FiniteDifferenceX) .^2 .+ bcDerivY(targetFldgArray[t].Values, FiniteDifferenceY) .^2) ./ (2 * parameters["dx"])^2            
    #         dFGSq = fgSq .- targetfgSq
    #         if weighting
    #             weight = traceArray[t].Values
    #         else
    #             weight = 1.0
    #         end
    #         activityArray[t].Values .+= weight .* parameters["beta"] .* dFGSq
    #     end
    # end

    # function TrainingStepQDotDiff!(grid, activityArray, nematicArray, targetNematicArray, parameters, targetFldgArray = [], weighting = false, traceArray = nothing)
    #     for t = 1:length(nematicArray)
    #         delQDot = NematicDerivative(grid, nematicArray, t)
    #         QStDot = NematicDerivative(grid, targetNematicArray, t)
    #         SubtractTensorSoA2D!(delQDot, QStDot)
    #         YSoA = GetY(grid, nematicArray[t], parameters)
    #         XtilDivSoA = GetXtilDiv(grid, nematicArray[t], parameters)
    #         SubtractTensorSoA2D!(YSoA, XtilDivSoA)
    #         contrSoA = MatrixDoubleDotMatrixOnSoA2D(grid, delQDot, YSoA)
    #         if weighting
    #             weight = traceArray[t].Values
    #         else
    #             weight = 1.0
    #         end
    #         activityArray[t].Values .+= weight .* parameters["beta"] .* contrSoA.Values
    #     end
    # end


    function ClampActivity!(activityArray, min, max)
        for t = 1:length(activityArray)
            activityArray[t].Values .= clamp.(activityArray[t].Values, min, max)
        end 
    end 

    function DiffusiveRegularization!(grid, activityArray, oldActivityArray, parameters)

        bcDerivX = BCDerivDict[parameters["bcBE_X"]]
        bcDerivY = BCDerivDict[parameters["bcBE_Y"]]

        for t in 1:length(activityArray)
            lapValues = (bcDerivX(oldActivityArray[t].Values, FiniteSecondDifferenceX) .+ bcDerivY(oldActivityArray[t].Values, FiniteSecondDifferenceY)) ./ (grid.dx)^2
            activityArray[t].Values .+= parameters["Dalpha"] .* lapValues 
        end

    end

    function GetXtilDiv(grid, nematicSoA, parameters, d = 3)

        bcx = parameters["bcBE_X"]
        bcy = parameters["bcBE_Y"]
        bcDerivX = BCDerivDict[bcx]
        bcDerivY = BCDerivDict[bcy]

        QPlusIdentitySoA = AddTensorSoA2D(grid, nematicSoA, IdentityMatrixSoA2D(grid, 1/d)) # Q_{ij} + (1/d) I_{ij}
        PSoA = MultiplyTensorSoA2D(grid, nematicSoA, -1 / parameters["friction"])
        (PsiX, PsiY, OmegaX, OmegaY) = OmegaPsiTensorSoA2D(grid, PSoA, bcx, bcy)

        MultiplyTensorSoA2D!(PsiX, parameters["lambdaBE"])
        MultiplyTensorSoA2D!(PsiY, parameters["lambdaBE"])
        PhiXSoA = SubtractTensorSoA2D(grid, PsiX, OmegaX)
        PhiYSoA = SubtractTensorSoA2D(grid, PsiY, OmegaY)

        PtilXSoA = GradTensorOnSoA2D(grid, PSoA, 1, bcDerivX, bcDerivY) # d_i P_{jx}
        PtilYSoA = GradTensorOnSoA2D(grid, PSoA, 2, bcDerivX, bcDerivY) # d_i P_{jy}

        dxdQ = TensorDerivativeSoA2D(grid, nematicSoA, 1, bcDerivX, bcDerivY) # d_x Q_{ij}
        dydQ = TensorDerivativeSoA2D(grid, nematicSoA, 2, bcDerivX, bcDerivY) # d_y Q_{ij}

        termAXSoA = AddTensorSoA2D(grid, MultiplyTensorByScalarSoA2D(grid, dxdQ, ScalarSoA2D(PSoA.XXValues)), 
                                        MultiplyTensorByScalarSoA2D(grid, dydQ, ScalarSoA2D(PSoA.YXValues))) # P_{kx} d_k Q_{ij}
        termAYSoA = AddTensorSoA2D(grid, MultiplyTensorByScalarSoA2D(grid, dxdQ, ScalarSoA2D(PSoA.XYValues)), 
                                        MultiplyTensorByScalarSoA2D(grid, dydQ, ScalarSoA2D(PSoA.YYValues))) # P_{ky} d_k Q_{ij}

        termBXSoA = MatrixDotMatrixOnSoA2D(grid, PhiXSoA, QPlusIdentitySoA) # Phit_{ikx} Qp_{kj}
        termBYSoA = MatrixDotMatrixOnSoA2D(grid, PhiYSoA, QPlusIdentitySoA) # Phit_{iky} Qp_{kj}

        termCXSoA = MatrixDotMatrixOnSoA2D(grid, QPlusIdentitySoA, PhiXSoA) # Qp_{ik} Phit_{kjx}
        termCYSoA = MatrixDotMatrixOnSoA2D(grid, QPlusIdentitySoA, PhiYSoA) # Qp_{ik} Phit_{kjy}

        QPtXSoA = MatrixDoubleDotMatrixOnSoA2D(grid, nematicSoA, PtilXSoA) # Q_{lk} Pt_{lkx}
        QPtYSoA = MatrixDoubleDotMatrixOnSoA2D(grid, nematicSoA, PtilYSoA) # Q_{lk} Pt_{lky}
        MultiplyScalarSoA2D!(QPtXSoA, -2 * parameters["lambdaBE"])
        MultiplyScalarSoA2D!(QPtYSoA, -2 * parameters["lambdaBE"])

        XtilXSoA = MultiplyTensorByScalarSoA2D(grid, QPlusIdentitySoA, QPtXSoA) # -2 lambda Qp_{ij} Q_{lk} Pt_{lkx}, term D
        XtilYSoA = MultiplyTensorByScalarSoA2D(grid, QPlusIdentitySoA, QPtYSoA) # -2 lambda Qp_{ij} Q_{lk} Pt_{lky}, term D

        SubtractTensorSoA2D!(XtilXSoA, termAXSoA)
        AddTensorSoA2D!(XtilXSoA, termBXSoA)
        AddTensorSoA2D!(XtilXSoA, termCXSoA) # B + C + D - A

        SubtractTensorSoA2D!(XtilYSoA, termAYSoA)
        AddTensorSoA2D!(XtilYSoA, termBYSoA)
        AddTensorSoA2D!(XtilYSoA, termCYSoA) # B + C + D - A

        dxXtilXSoA =TensorDerivativeSoA2D(grid, XtilXSoA, 1, bcDerivX, bcDerivY) # d_x Xtil_{ijx}
        dyXtilYSoA =TensorDerivativeSoA2D(grid, XtilYSoA, 2, bcDerivX, bcDerivY) # d_y Xtil_{ijy}

        return AddTensorSoA2D(grid, dxXtilXSoA, dyXtilYSoA)

    end

    function dThetadQxx(a, b, c)
        denom = 2 * sqrt((a + c)^2 * (2*a + c) * (a+2*c))
        return -sign(b) * c / denom
    end


    function dThetadQyy(a, b, c)
        denom = 2 * sqrt((a + c)^2 * (2*a + c) * (a+2*c))
        return sign(b) * a / denom
    end
        
    function ThetaFromQ(grid, c)
        vecSoA = BerisEdwards.GetUnitDirectorFromTensor2DSoA(grid, nematicSoA)
        return Analysis.thetaFromNemSoA(vecSoA.XValues, vecSoA.YValues)

    end

    function GetdThetadQ(grid, nematicSoA)
        dThetaSoA = TensorSoA2D(grid);
        for i=1:grid.Nx, j=1:grid.Ny    
            a = nematicSoA.XXValues[i,j]
            b = nematicSoA.XYValues[i,j]
            c = nematicSoA.YYValues[i,j]
            dThetaSoA.XXValues[i,j] = dThetadQxx(a, b, c) 
            dThetaSoA.XYValues[i,j] = 0.0
            dThetaSoA.YXValues[i,j] = 0.0
            dThetaSoA.YYValues[i,j] = dThetadQyy(a, b, c)
        end
        return dThetaSoA
    end 

    function GetZ(grid, nematicSoA, beParams, parameters)
        eSoA = BerisEdwards.EricksenStressTensorQ2DSoA(grid, nematicSoA, beParams, parameters["bcBE_X"], parameters["bcBE_Y"])
        vESoA = DivTensorOnSoA2D(grid, MatrixTransposeOnSoA2D(grid, eSoA), BCDerivDict[parameters["bcBE_X"]], BCDerivDict[parameters["bcBE_Y"]])
        MultiplyVectorSoA2D!(vESoA, 1/parameters["friction"])
        (OmegaESoA, PsiESoA) = OmegaPsi2DSoA(grid, vESoA, parameters["bcLB_mX"][1:3], parameters["bcLB_mY"][1:3])
        SSoA = BerisEdwards.STens2DSoA(grid, vESoA, nematicSoA, OmegaESoA, PsiESoA, beParams.lambda, beParams.d)
        adTermSoA = BerisEdwards.AdvectionTermSoA(grid, vESoA, nematicSoA, BCDerivDict[parameters["bcBE_X"]], BCDerivDict[parameters["bcBE_Y"]])
        SubtractTensorSoA2D!(SSoA, adTermSoA)

        HSoA = BerisEdwards.HTens2DSoA(grid, nematicSoA, beParams.A0, beParams.U, beParams.L, beParams.d, BCDerivDict[parameters["bcBE_X"]], BCDerivDict[parameters["bcBE_Y"]])
        MultiplyTensorSoA2D!(HSoA, -beParams.Gamma)

        return SubtractTensorSoA2D(grid, HSoA, SSoA)
    end

    function GetY(grid, nematicSoA, parameters)
        yASoA = DivTensorOnSoA2D(grid, MatrixTransposeOnSoA2D(grid, nematicSoA), BCDerivDict[parameters["bcBE_X"]], BCDerivDict[parameters["bcBE_Y"]])
        MultiplyVectorSoA2D!(yASoA, -1/parameters["friction"])
        (OmegaASoA, PsiASoA) = OmegaPsi2DSoA(grid, yASoA, parameters["bcLB_mX"][1:3], parameters["bcLB_mY"][1:3])
        SSoA = BerisEdwards.STens2DSoA(grid, yASoA, nematicSoA, OmegaASoA, PsiASoA, parameters["lambdaBE"], 3)
        adTermSoA = BerisEdwards.AdvectionTermSoA(grid, yASoA, nematicSoA, BCDerivDict[parameters["bcBE_X"]], BCDerivDict[parameters["bcBE_Y"]])
        SubtractTensorSoA2D!(SSoA, adTermSoA)

        return SSoA
    end

    function GetAlphaForTheta(grid, nematicSoA, beParams, parameters, tol = 1e-4)
        dThetadQSoA = GetdThetadQ(grid, nematicSoA)
        ZSoA = GetZ(grid, nematicSoA, beParams, parameters)
        YSoA = GetY(grid, nematicSoA, parameters)
        ZPSoA = MatrixDoubleDotMatrixOnSoA2D(grid, ZSoA, dThetadQSoA)
        YPSoA = MatrixDoubleDotMatrixOnSoA2D(grid, YSoA, dThetadQSoA)
        #AddScalarSoA2D!(YPSoA, ScalarSoA2D(grid, tol))

        return DivideScalarSoA2D(grid, ZPSoA, YPSoA)
    end


    function ComputeRHSAlpha(grid, predAlpha, f, trParams, bcDerivX, bcDerivY)
        values = trParams.beta .* f.Values .- trParams.gamma .* predAlpha.Values
        return ScalarSoA2D(values)
    end

    function PredictorCorrectorStepAlpha!(grid, activityField, nematicSoA, dt, trParams, beParams, bcx, bcy)

        bcDerivX = BCDerivDict[bcx]
        bcDerivY = BCDerivDict[bcy]
        b = GetBoundariesFromConditions(grid, bcx, bcy)

        f = BerisEdwards.LdGEnergy(grid, nematicSoA, beParams.A0, beParams.U, beParams.L, beParams.d)

        predAlpha = deepcopy(activityField)
        
        rhs1 =  ComputeRHSAlpha(grid, predAlpha, f, trParams, bcDerivX, bcDerivY)
        predAlpha.Values[b[1]:b[2],b[3]:b[4]] .= predAlpha.Values[b[1]:b[2],b[3]:b[4]] .+ dt .* rhs1.Values[b[1]:b[2],b[3]:b[4]]

        rhs2 =  ComputeRHSAlpha(grid, predAlpha, f, trParams, bcDerivX, bcDerivY)
        activityField.Values[b[1]:b[2],b[3]:b[4]] .= activityField.Values[b[1]:b[2],b[3]:b[4]] .+ (0.5 .* dt .* (rhs1.Values[b[1]:b[2],b[3]:b[4]] .+ rhs2.Values[b[1]:b[2],b[3]:b[4]]))
    end


    struct ExternalForceTimeSchedule
        Values::Array{Real}

        function ExternalForceTimeSchedule(timeDomain, func) # takes a generic function as second argument
            vals = map(x -> func(x), timeDomain)
            return new(vals)
        end

        function ExternalForceTimeSchedule(vals) # takes a generic function as second argument
            return new(vals)
        end

    end

    struct ExternalForce2D
        SpatialPattern
        TimeSchedule::ExternalForceTimeSchedule

        function ExternalForce2D(spatialPattern, timeSchedule::ExternalForceTimeSchedule)
            return new(spatialPattern, timeSchedule)
        end

    end

end
