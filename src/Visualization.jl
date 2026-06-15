module Visualization

    include("MathFunctions.jl")
    using .MathFunctions

    include("SharedStructs.jl")
    using .SharedStructs

    include("Analysis.jl")

    include("Training.jl")

    include("BerisEdwards.jl")

    using Interpolations
    using GLMakie
    using FFTW
    using Statistics
    using ColorTypes



    ########################################################################################
    #
    #                               Helper visualization functions
    #
    ########################################################################################

    FVF(vec) = Vector{Float64}(vec)


    function GetDens(t, grid, col, nematicArray, activityArray, velocityArray, parameters)
        if col == "dens" # density
            dens = Observable(densityArray[t].Values)
        elseif col == "pol" # P orientation
            dens = Observable(Analysis.thetaFromPVecSoA(directorArray[t].XValues, directorArray[t].YValues))
        elseif col == "nemO" # Q magnitude
            dens = Observable((BerisEdwards.GetMagntiudeFromTensor2DSoA(grid, nematicArray[t])).Values)
        elseif col == "nemD" # Q orientation
            vecSoA = BerisEdwards.GetUnitDirectorFromTensor2DSoA(grid, nematicArray[t])
            dens = Observable(Analysis.thetaFromNemSoA(vecSoA.XValues, vecSoA.YValues))
        elseif col == "ldg" 
            dens = Observable(BerisEdwards.FreeEnergy(grid, nematicArray[t], parameters["A0BE"], parameters["UBE"], parameters["LBE"], 3,  parameters["bcBE_X"],  parameters["bcBE_Y"]).Values .- BerisEdwards.GetEqFldg(parameters["A0BE"], parameters["UBE"]))
        elseif col == "ldgCurv" 
            ldg = BerisEdwards.FreeEnergy(grid, nematicArray[t], parameters["A0BE"], parameters["UBE"], parameters["LBE"], 3,  parameters["bcBE_X"],  parameters["bcBE_Y"]).Values
            bcDerivX = BCDerivDict[parameters["bcBE_X"]]
            bcDerivY = BCDerivDict[parameters["bcBE_Y"]]
            dens = Observable((bcDerivX(ldg, FiniteSecondDifferenceX) .+ bcDerivY(ldg, FiniteSecondDifferenceY)) ./ (grid.dx)^2)
        elseif col == "tor" # torque
            dens = Observable(Analysis.TorqueDensitySoA(sigmaVEArray[t].YXValues, sigmaVEArray[t].XYValues))
        elseif col == "vor" # vorticity
            dens = Observable(Analysis.VorticitySoA(grid, velocityArray[t], parameters["bcLB_mX"][1:3], parameters["bcLB_mY"][1:3]))
        elseif col == "speed" # velocity magnitude
            dens = Observable(sqrt.(DotProductOnSoA2D(grid, velocityArray[t], velocityArray[t]).Values))
        elseif col == "diss" # viscous dissipation
            dens = Observable(Analysis.ViscousDissipation(grid,  velocityArray[t], parameters["bcLB_mX"][1:3], parameters["bcLB_mY"][1:3]).Values)
        elseif col == "sxy" # element of sigmaVE
            dens = Observable(sigmaVEArray[t].XYValues)
        elseif col == "tr" # trace of sigmaVE
            dens = Observable(sigmaVEArray[t].XXValues .+ 0 .* sigmaVEArray[t].YYValues)
        elseif col == "vef" # magnitude of forceVE
            viscoelasticForceSoA = DivTensorOnSoA2D(grid, MatrixTransposeOnSoA2D(grid, sigmaVEArray[t]), BCDerivDict[parameters["bcVE_X"]], BCDerivDict[parameters["bcVE_Y"]])
            dens = Observable(VectorNormSoA(viscoelasticForceSoA).Values)
        elseif col == "divV" # velocity divergence
            dens = Observable(Analysis.DivV(grid, velocityArray[t], parameters["bcLB_mX"][1:3], parameters["bcLB_mY"][1:3]))
        elseif col == "act" # velocity divergence
            dens = Observable(activityArray[t].Values)
        else
            error("Color argument not recognized.")
        end
        return dens
    end

    function UpdateDens!(t, grid, dens, col, nematicArray, activityArray, velocityArray, parameters)
        if col == "dens"
            dens[] = densityArray[t].Values
        elseif col == "pol"
            dens[] = Analysis.thetaFromPVecSoA(directorArray[t].XValues, directorArray[t].YValues)
        elseif col == "nemO"
            dens[] = (BerisEdwards.GetMagntiudeFromTensor2DSoA(grid, nematicArray[t])).Values
        elseif col == "nemD"
            vecSoA = BerisEdwards.GetUnitDirectorFromTensor2DSoA(grid, nematicArray[t])
            dens[] = Analysis.thetaFromNemSoA(vecSoA.XValues, vecSoA.YValues)
        elseif col == "tor"
            dens[] = Analysis.TorqueDensitySoA(sigmaVEArray[t].YXValues, sigmaVEArray[t].XYValues)
        elseif col == "ldg" 
            dens[] = BerisEdwards.FreeEnergy(grid, nematicArray[t], parameters["A0BE"], parameters["UBE"], parameters["LBE"], 3,  parameters["bcBE_X"],  parameters["bcBE_Y"]).Values .- BerisEdwards.GetEqFldg(parameters["A0BE"], parameters["UBE"])
        elseif col == "vor"
            dens[] = Analysis.VorticitySoA(grid, velocityArray[t], parameters["bcLB_mX"][1:3], parameters["bcLB_mY"][1:3]) 
        elseif col == "divV"
            dens[] = Analysis.DivV(grid, velocityArray[t], parameters["bcLB_mX"][1:3], parameters["bcLB_mY"][1:3])
        elseif col == "vef" # magnitude of forceVE
            viscoelasticForceSoA = DivTensorOnSoA2D(grid, MatrixTransposeOnSoA2D(grid, sigmaVEArray[t]), BCDerivDict[parameters["bcVE_X"]], BCDerivDict[parameters["bcVE_Y"]])
            dens[] = VectorNormSoA(viscoelasticForceSoA).Values
        elseif col == "act"
            dens[] = activityArray[t].Values
        end
    end


    function GetduVecs(t, grid, arrows, arrowFac, nematicArray, velocityArray, parameters)
        if arrows == "vel"
            duVecs = Observable(arrowFac * [Point2(velocityArray[t].XValues[i,j], velocityArray[t].YValues[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny])
        elseif arrows == "pol"
            duVecs = Observable(arrowFac * [Point2(directorArray[t].XValues[i,j], directorArray[t].YValues[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny])
        elseif arrows == "nem"
            vecSoA = BerisEdwards.GetUnitDirectorFromTensor2DSoA(grid, nematicArray[t])
            us = []
            vs = []
            for i = 1:grid.Nx
                for j = 1:grid.Ny
                    push!(us, arrowFac * vecSoA.XValues[i,j])
                    push!(vs, arrowFac * vecSoA.YValues[i,j])
                end 
            end 
            #duVecs = [Observable(us), Observable(vs)]
            duVecs = [us, vs]
        elseif arrows == "gradf"
            ldg = BerisEdwards.FreeEnergy(grid, nematicArray[t], parameters["A0BE"], parameters["UBE"], parameters["LBE"], 3,  parameters["bcBE_X"],  parameters["bcBE_Y"]).Values .- BerisEdwards.GetEqFldg(parameters["A0BE"], parameters["UBE"])
            bcDerivX = BCDerivDict[parameters["bcBE_X"]]
            bcDerivY = BCDerivDict[parameters["bcBE_Y"]]
            gradFx = bcDerivX(ldg, FiniteDifferenceX) ./ (2 * parameters["dx"])
            gradFy = bcDerivY(ldg, FiniteDifferenceY) ./ (2 * parameters["dx"])
            duVecs = Observable(arrowFac * [Point2(gradFx[i,j], gradFy[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny])
        elseif arrows == "divS"
            divS = Analysis.DivS(grid, sigmaVEArray[t], parameters["bcVE_X"], parameters["bcVE_Y"])
            duVecs = Observable(arrowFac * [Point2(divS.XValues[i,j], divS.YValues[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny])
        elseif arrows == "diva"
            if parameters["BEModel"] == "P"
                aSoA = BerisEdwards.ActiveStressTensorP2DSoA(directorArray[t], grid, BerisEdwards.ActiveParams(parameters["zeta"]))
            else 
                aSoA = BerisEdwards.ActiveStressTensorQ2DSoA(nematicArray[t], grid, BerisEdwards.ActiveParams(parameters["zeta"]))
            end
            diva = Analysis.DivS(grid, MatrixTransposeOnSoA2D(grid, aSoA), parameters["bcBE_X"], parameters["bcBE_Y"])
            duVecs = Observable(arrowFac * [Point2(diva.XValues[i,j], diva.YValues[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny])
        elseif arrows == "divE"
            if parameters["BEModel"] == "P"
                beParams = BerisEdwards.BEPParams(parameters["xiBE"], parameters["alphaBE"], parameters["betaBE"], parameters["kappaBE"], parameters["GammaBE"], parameters["tauBE"])
                eSoA = BerisEdwards.EricksenStressTensorP2DSoA(grid, directorArray[t], beParams, parameters["bcBE_X"], parameters["bcBE_Y"])
            else 
                beParams = BerisEdwards.BEQParams(parameters["lambdaBE"], parameters["A0BE"], parameters["UBE"], parameters["LBE"], parameters["GammaBE"])
                eSoA = BerisEdwards.EricksenStressTensorQ2DSoA(grid, nematicArray[t], beParams, parameters["bcBE_X"], parameters["bcBE_Y"])
            end
            dive = Analysis.DivS(grid, MatrixTransposeOnSoA2D(grid, eSoA), parameters["bcBE_X"], parameters["bcBE_Y"])
            duVecs = Observable(arrowFac * [Point2(dive.XValues[i,j], dive.YValues[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny])
        else
            error("Arrow argument not recognized.")
        end
        return duVecs
    end

    function UpdateDuVecs!(t, grid, duVecs, arrows, arrowFac, nematicArray, velocityArray, parameters)
        if arrows == "vel"
            duVecs[] = [arrowFac * Point2(velocityArray[t].XValues[i,j], velocityArray[t].YValues[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny]
        elseif arrows == "pol"
            duVecs[] = [arrowFac * Point2(directorArray[t].XValues[i,j], directorArray[t].YValues[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny]
        elseif arrows == "nem"
            vecSoA = BerisEdwards.GetUnitDirectorFromTensor2DSoA(grid, nematicArray[t])
            us = []
            vs = []
            for i = 1:grid.Nx
                for j = 1:grid.Ny
                    push!(us, arrowFac * vecSoA.XValues[i,j])
                    push!(vs, arrowFac * vecSoA.YValues[i,j])
                end 
            end 
            duVecs[1].val = us
            duVecs[2].val = vs
        elseif arrows == "divS"
            divS = Analysis.DivS(grid, sigmaVEArray[t], parameters["bcVE_X"], parameters["bcVE_Y"])
            duVecs[] = arrowFac * [Point2(divS.XValues[i,j], divS.YValues[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny]
        elseif arrows == "diva"
            if parameters["BEModel"] == "P"
                aSoA = BerisEdwards.ActiveStressTensorP2DSoA(directorArray[t], grid, BerisEdwards.ActiveParams(parameters["zeta"]))
            else 
                aSoA = BerisEdwards.ActiveStressTensorQ2DSoA(nematicArray[t], grid, BerisEdwards.ActiveParams(parameters["zeta"]))
            end
            diva = Analysis.DivS(grid, MatrixTransposeOnSoA2D(grid, aSoA), parameters["bcBE_X"], parameters["bcBE_Y"])
            duVecs[] = arrowFac * [Point2(diva.XValues[i,j], diva.YValues[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny]
        elseif arrows == "divE"
            if parameters["BEModel"] == "P"
                beParams = BerisEdwards.BEPParams(parameters["xiBE"], parameters["alphaBE"], parameters["betaBE"], parameters["kappaBE"], parameters["GammaBE"], parameters["tauBE"])
                eSoA = BerisEdwards.EricksenStressTensorP2DSoA(grid, directorArray[t], beParams, parameters["bcBE_X"], parameters["bcBE_Y"])
            else 
                beParams = BerisEdwards.BEQParams(parameters["lambdaBE"], parameters["A0BE"], parameters["UBE"], parameters["LBE"], parameters["GammaBE"])
                eSoA = BerisEdwards.EricksenStressTensorQ2DSoA(grid, nematicArray[t], beParams, parameters["bcBE_X"], parameters["bcBE_Y"])
            end
            dive = Analysis.DivS(grid, MatrixTransposeOnSoA2D(grid, eSoA), parameters["bcBE_X"], parameters["bcBE_Y"])
            duVecs[] = arrowFac * [Point2(dive.XValues[i,j], dive.YValues[i,j]) for i = 1:grid.Nx, j = 1:grid.Ny]
        end
    end

    function GetPts(grid)
        xs = map(x-> SharedStructs.GetGridPoint2D(x,1,grid)[1], 1:grid.Nx)
        ys = map(y-> SharedStructs.GetGridPoint2D(1,y,grid)[2], 1:grid.Ny)
        return (xs, ys, vec(Point2.(xs, ys')))
    end

    # function DecimateArrows!(grid, pts, duVecs, skip, halfOff = false)
    #     if (!halfOff)
    #         nxs = map(x-> SharedStructs.GetGridPoint2D(x,1,grid)[1], 1:skip:grid.Nx)
    #         nys = map(y-> SharedStructs.GetGridPoint2D(1,y,grid)[2], 1:skip:grid.Ny)
    #         duVecs[] = duVecs[][1:skip:end, 1:skip:end]
    #         return vec(Point2.(nxs, nys'))
    #     else 
    #         nxs = []
    #         nys = []
    #         nus = []
    #         nvs = []
    #         for i = 1:skip:grid.Nx
    #             for j = 1:skip:grid.Ny
    #                 push!(nxs, SharedStructs.GetGridPoint2D(i,j,grid)[1] - 0.5 * duVecs[1][][(i-1) * grid.Nx + j])
    #                 push!(nys, SharedStructs.GetGridPoint2D(i,j,grid)[2] - 0.5 * duVecs[2][][(i-1) * grid.Nx + j])
    #                 push!(nus, duVecs[1][][(i-1) * grid.Nx + j])
    #                 push!(nvs, duVecs[2][][(i-1) * grid.Nx + j])
    #             end 
    #         end 
    #         duVecs[1].val = nus
    #         duVecs[2].val = nvs
    #         return [nxs, nys]
    #     end 
    # end

    function DecimateArrows!(grid, pts, duVecs, skip, halfOff = false)
        if (!halfOff)
            nxs = map(x-> SharedStructs.GetGridPoint2D(x,1,grid)[1], 1:skip:grid.Nx)
            nys = map(y-> SharedStructs.GetGridPoint2D(1,y,grid)[2], 1:skip:grid.Ny)
            duVecs = duVecs[1:skip:end, 1:skip:end]
            return vec(Point2.(nxs, nys'))
        else 
            nxs = []
            nys = []
            nus = []
            nvs = []
            for i = 1:skip:grid.Nx
                for j = 1:skip:grid.Ny
                    push!(nxs, SharedStructs.GetGridPoint2D(i,j,grid)[1] - 0.5 * duVecs[1][(i-1) * grid.Ny + j])
                    push!(nys, SharedStructs.GetGridPoint2D(i,j,grid)[2] - 0.5 * duVecs[2][(i-1) * grid.Ny + j])
                    push!(nus, duVecs[1][(i-1) * grid.Ny + j])
                    push!(nvs, duVecs[2][(i-1) * grid.Ny + j])
                end 
            end 
            duVecs[1] = nus
            duVecs[2] = nvs
            #println(nus[1:10])
            #println(nxs[1:10])
            return [nxs, nys]
        end 
    end

    function DrawHeatMap!(scene, xs, ys, dens, col, colorrange)
        if col == "pol"
            #GLMakie.heatmap!(scene, xs, ys, dens, colorrange = (-pi/2, pi/2), colormap = range(LCHab(70,70,0), stop=LCHab(70,70,360), length=90))
            GLMakie.heatmap!(scene, xs, ys, dens, colorrange = (-pi, pi), colormap = range(LCHab(70,70,0), stop=LCHab(70,70,360), length=90))
        elseif col == "nemD"
            GLMakie.heatmap!(scene, xs, ys, dens, colorrange = (0, pi), colormap = range(LCHab(70,70,0), stop=LCHab(70,70,360), length=90))
        else
            GLMakie.heatmap!(scene, xs, ys, dens, colorrange=colorrange, interpolate = true) # (-5e-4, 5e-4)
        end
    end

    function DrawHeatMapNS!(xs, ys, dens, col, colorrange)
        if col == "pol"
            hm = GLMakie.heatmap!(xs, ys, dens, colorrange = (pi/4 - 0.5 , pi/4 + 0.5), colormap = range(LCHab(70,70,0), stop=LCHab(70,70,360), length=90))
            #hm = GLMakie.heatmap!(xs, ys, dens, colorrange = (-pi, pi), colormap = range(LCHab(70,70,0), stop=LCHab(70,70,360), length=90))
        elseif col == "nemD"
            hm = GLMakie.heatmap!(xs, ys, dens, colorrange = (0, pi), colormap = range(LCHab(70,70,0), stop=LCHab(70,70,360), length=90))
        else
            hm = GLMakie.heatmap!(xs, ys, dens, colorrange=colorrange, interpolate = true) # (-5e-4, 5e-4)
        end
        return hm
    end

    function SetLims!(scene, grid)
        #Makie.xlims!(scene, 0, grid.Nx+1)
        #Makie.ylims!(scene, 0, grid.Ny+1)
        Makie.xlims!(0, grid.Nx+1)
        Makie.ylims!(0, grid.Ny+1)
    end

    function SetLimsNS!(ax, grid, off = 0)
        Makie.xlims!(ax, 0 + off, grid.Nx+1 - off)
        Makie.ylims!(ax, 0 + off, grid.Ny+1 - off)
    end

    function GetStreamFunction(grid, velocityArray)
        xObservables = 1:1:grid.Nx
        yObservables = 1:1:grid.Ny
        Observables = (xObservables, yObservables)
        interpolationXFuncList = [interpolate(Observables, velocityArray[t].XValues, Gridded(Linear())) for t in 1:length(velocityArray)]
        interpolationYFuncList = [interpolate(Observables, velocityArray[t].YValues, Gridded(Linear())) for t in 1:length(velocityArray)]
        streamFunction(x::Point2, t) = Point2(
            interpolationXFuncList[t](x[1], x[2]),
            interpolationYFuncList[t](x[1], x[2]))
        return streamFunction
    end

    function GetIBPositions(t, ObservablePositionArray, rExtArray)
        posX = Observable(vcat([n[1] for n in ObservablePositionArray[t]], ObservablePositionArray[t][1][1]))
        posY = Observable(vcat([n[2] for n in ObservablePositionArray[t]], ObservablePositionArray[t][1][2]))
        extX = Observable([rExtArray[t][1]])
        extY = Observable([rExtArray[t][2]])
        comX = Observable([ImmBound.CenterOfMassPos(ObservablePositionArray[t])[1]])
        comY = Observable([ImmBound.CenterOfMassPos(ObservablePositionArray[t])[2]])
        comXK = [ImmBound.CenterOfMassPos(ObservablePositionArray[1])[1]]
        comYK = [ImmBound.CenterOfMassPos(ObservablePositionArray[1])[2]]
        tComX = [ImmBound.CenterOfMassPos(ObservablePositionArray[i])[1] for i = 1:t]
        tComY = [ImmBound.CenterOfMassPos(ObservablePositionArray[i])[2] for i = 1:t]
        tComX_n = Observable(tComX)
        tComY_n = Observable(tComY)
        pos1X = Observable([ObservablePositionArray[t][1][1]])
        pos1Y = Observable([ObservablePositionArray[t][1][2]])

        IBPosDict = Dict(
        "posX" => posX,
        "posY" => posY,
        "extX" => extX,
        "extY" => extY,
        "comX" => comX,
        "comY" => comY,
        "comXK" => comXK,
        "comYK" => comYK,
        "tComX" => tComX,
        "tComY" => tComY,
        "tComX_n" => tComX_n,
        "tComY_n" => tComY_n,
        "pos1X" => pos1X,
        "pos1Y" => pos1Y,
        )

        return IBPosDict
    end

    function UpdateIBPositions!(t, IBPosDict, ObservablePositionArray, rExtArray)
        newIBPosDict = GetIBPositions(t, ObservablePositionArray, rExtArray)

        IBPosDict["posX"][] = newIBPosDict["posX"][]
        IBPosDict["posY"][] = newIBPosDict["posY"][]
        IBPosDict["extX"][] = newIBPosDict["extX"][]
        IBPosDict["extY"][] = newIBPosDict["extY"][]
        IBPosDict["comX"][] = newIBPosDict["comX"][]
        IBPosDict["comY"][] = newIBPosDict["comY"][]
        IBPosDict["comXK"] = newIBPosDict["comXK"]
        IBPosDict["comYK"] = newIBPosDict["comYK"]
        IBPosDict["tComX"] = newIBPosDict["tComX"]
        IBPosDict["tComY"] = newIBPosDict["tComY"]
        IBPosDict["tComX_n"].val = newIBPosDict["tComX"]
        IBPosDict["tComY_n"][] = newIBPosDict["tComY"]
        IBPosDict["pos1X"][] = newIBPosDict["pos1X"][]
        IBPosDict["pos1Y"][] = newIBPosDict["pos1Y"][]

    end

    function UpdateIBColors!(t, eColor, eColor1, eColor2, parameters, kArray)
        if kArray[t] > (parameters["kExt"] / 2)
            eColor[] = eColor1
        else
            eColor[] = eColor2
        end
    end

    function DrawIBPositions!(scene, IBPosDict, linewidth, markersize, tracking, p1Bool, iColor, eColor, cColor, oColor, tColor, p1Color)
        if tracking
            GLMakie.lines!(scene, IBPosDict["tComX_n"], IBPosDict["tComY_n"], color = tColor, linewidth = linewidth / 2)
        end
        GLMakie.lines!(scene, IBPosDict["posX"], IBPosDict["posY"], color = iColor, linewidth = linewidth)
        GLMakie.scatter!(scene, IBPosDict["extX"], IBPosDict["extY"], markersize = markersize, color = eColor)
        GLMakie.scatter!(scene, IBPosDict["comX"], IBPosDict["comY"], markersize = markersize, color = cColor)
        GLMakie.scatter!(scene, IBPosDict["comXK"], IBPosDict["comYK"], markersize = markersize, color = oColor)
        if p1Bool
            GLMakie.scatter!(scene, IBPosDict["pos1X"], IBPosDict["pos1Y"], markersize = markersize, color = p1Color)
        end
    end

    function DrawIBPositionsNS!(IBPosDict, linewidth, markersize, tracking, p1Bool, iColor, eColor, cColor, oColor, tColor, p1Color)
        if tracking
            GLMakie.lines!(IBPosDict["tComX_n"], IBPosDict["tComY_n"], color = tColor, linewidth = linewidth / 2)
        end
        GLMakie.lines!(IBPosDict["posX"], IBPosDict["posY"], color = iColor, linewidth = linewidth)
        GLMakie.scatter!(IBPosDict["extX"], IBPosDict["extY"], markersize = markersize, color = eColor)
        GLMakie.scatter!(IBPosDict["comX"], IBPosDict["comY"], markersize = markersize, color = cColor)
        #GLMakie.scatter!(IBPosDict["comXK"], IBPosDict["comYK"], markersize = markersize, color = oColor)
        if p1Bool
            GLMakie.scatter!(IBPosDict["pos1X"], IBPosDict["pos1Y"], markersize = markersize, color = p1Color)
        end
    end

    function DrawTextBox!(str ;textPosition = [5, 76], boff = 1.2, loff = 0.1, w = 20, h = 3, sw = 4, ts = 40)
        poly!(Rect(textPosition[1] - boff, textPosition[2] - loff, w, h), color = :white,
            strokecolor = :black, strokewidth = sw)
        GLMakie.text!(str,
            position = (textPosition[1], textPosition[2]), textsize = ts)
    end

    function NegLog(x)
        if x < 0
            return -log(-x)
        elseif x == 0
            return 0
        else 
            return log(x)
        end 
    end

    function GetNematicTrajectory(grid, t, nematicArray, bcx, bcy)
        posListPlusX = []
        posListPlusY = []
        posListMinX = []
        posListMinY = []
        
        for tp = 1:t
            agentHandler = Training.AgentHandler(grid, nematicArray[tp], bcx, bcy)
            push!(posListPlusX, agentHandler.PlusDefects[1].Position[1])
            push!(posListPlusY, agentHandler.PlusDefects[1].Position[2])
            push!(posListMinX, agentHandler.MinusDefects[1].Position[1])
            push!(posListMinY, agentHandler.MinusDefects[1].Position[2])
        end 

        return (Observable(Vector{Float64}(posListPlusX)), Observable(Vector{Float64}(posListPlusY)), 
            Observable(Vector{Float64}(posListMinX)), Observable(Vector{Float64}(posListMinY)))

    end 

    function UpdateNematicTrajectory!(grid, posListPlusX, posListPlusY, posListMinX, posListMinY, t, nematicArray, bcx, bcy, unPackFac = 0)
        newPosListPlusX = []
        newPosListPlusY = []
        newPosListMinX = []
        newPosListMinY = []
        
        if unPackFac == 0
            tMin = 1
            tMax = t 
        else 
            if t % unPackFac == 0
                tMin = 1
                tMax = 1 
            else 
                tMin = Int(floor(t / unPackFac) * unPackFac) + 1
                #println(tMin)
                tMax = Int(tMin + (t % unPackFac))
                #println(tMax)
            end 
        end

        for tp = tMin:tMax
            try
                agentHandler = Training.AgentHandler(grid, nematicArray[tp], bcx, bcy)
                push!(newPosListPlusX, agentHandler.PlusDefects[1].Position[1])
                push!(newPosListPlusY, agentHandler.PlusDefects[1].Position[2])
                push!(newPosListMinX, agentHandler.MinusDefects[1].Position[1])
                push!(newPosListMinY, agentHandler.MinusDefects[1].Position[2])
            catch 
            end
        end 

        posListPlusX.val = Vector{Float64}(newPosListPlusX)
        posListPlusY[] = Vector{Float64}(newPosListPlusY)
        posListMinX.val = Vector{Float64}(newPosListMinX)
        posListMinY[] = Vector{Float64}(newPosListMinY)

    end 

    function ClearNematicTrajectory!(grid, posListPlusX, posListPlusY, posListMinX, posListMinY, t, nematicArray, bcx, bcy)

        posListPlusX.val = Vector{Float64}([])
        posListPlusY[] = Vector{Float64}([])
        posListMinX.val = Vector{Float64}([])
        posListMinY[] = Vector{Float64}([])

    end 

    function GetNematicOrientation(grid, t, nematicArray, bcx, bcy)

        agentHandler = Training.AgentHandler(grid, nematicArray[t], bcx, bcy)

        orPlus = agentHandler.PlusDefects[1].Orientation
        orMint = agentHandler.MinusDefects[1].Orientation

        orMin = orMint

        fac = 4

        nemDict = Dict(

        "posPlus" => Observable([Point2(agentHandler.PlusDefects[1].Position...)]),
        "plusU" => Observable([Point2(fac * cos(orPlus), fac * sin(orPlus))]),

        "posMin" => Observable([Point2(agentHandler.MinusDefects[1].Position...)]),
        "minU1" => Observable([Point2(fac * cos(orMin), fac * sin(orMin))]),
        "minU2" => Observable([Point2(fac * cos(orMin + 2*pi/3), fac * sin(orMin + 2*pi/3))]),
        "minU3" => Observable([Point2(fac * cos(orMin + 4*pi/3), fac * sin(orMin + 4*pi/3))]),

        )

        return nemDict
    end

    function UpdateNematicOrientation!(grid, nemDict, t, nematicArray, bcx, bcy)

        agentHandler = Training.AgentHandler(grid, nematicArray[t], bcx, bcy)

        try
            orPlus = agentHandler.PlusDefects[1].Orientation
            orMin = agentHandler.MinusDefects[1].Orientation

            fac = 4

            nemDict["posPlus"][] = [Point2(agentHandler.PlusDefects[1].Position...)]
            nemDict["plusU"][] =[Point2(fac * cos(orPlus), fac * sin(orPlus))]

            nemDict["posMin"][] = [Point2(agentHandler.MinusDefects[1].Position...)]
            nemDict["minU1"][] = [Point2(fac * cos(orMin), fac * sin(orMin))]
            nemDict["minU2"][] = [Point2(fac * cos(orMin + 2*pi/3), fac * sin(orMin + 2*pi/3))]
            nemDict["minU3"][] = [Point2(fac * cos(orMin + 4*pi/3), fac * sin(orMin + 4*pi/3))]
        catch
        end

    end
        


    ########################################################################################
    #
    #                               Main visualization functions
    #
    ########################################################################################


    function AnimateTrajectoryArrows(parameters,  velocityArray, nematicArray, activityArray;
        targetNematicArray = [], unPackFac = 0,
        arrows = "vel", col = "dens", defects = "none", arrowFac = 1e0, arrowSkip = 1, arrowWidth = 1, arrowHead = 1, arrowOp = 1,
        markersize = 20,
        off = 0, ar = 1,
        colorrange = (0.99, 1.001), recording = false, moviePath = "", sleepLength = 0.1, res = 2000, cScaleFac = 1,
        fontsize = 35, ticks = [1], tickLabels = [""], xlabel = "", ylabel = "", clabel = "")

        grid = Analysis.GetGrid(parameters)
        (xs, ys, pts) = GetPts(grid)

        f = Figure(resolution = (res, ar * res), fontsize = fontsize, font = "Arial", dpi = 300)
        #tickLabels = [string((t - ticks[Int(ceil(length(ticks)/2))]) * parameters["Cx"] * fac ) for t in ticks]
        ax = Axis(f[1, 1],
            xlabel = xlabel,
            ylabel = ylabel,
            xticks = (ticks, tickLabels),
            yticks = (ticks, tickLabels)
        )

        dens = GetDens(1, grid, col, nematicArray, activityArray, velocityArray, parameters)
        dens[] = dens[] .* cScaleFac
        hm = DrawHeatMapNS!(xs, ys, dens, col, colorrange)
        if length(off) == 1
            SetLimsNS!(ax, grid, off)
        else
            SetLimsNS!(ax, grid, 0)
            Makie.xlims!(ax, off[1], off[2])
            Makie.ylims!(ax, off[3], off[4])
        end
        GLMakie.Colorbar(f[1,2], hm, label = clabel)
        duVecs = GetduVecs(1, grid, arrows, arrowFac, nematicArray, velocityArray, parameters)
        if arrows == "nem"
            halfOff = true 
        else
            halfOff = false 
        end
        npts = DecimateArrows!(grid, pts, duVecs, arrowSkip, halfOff)
        if arrows != "nem"
            arrows!(npts, duVecs, linewidth = arrowWidth, arrowsize = arrowHead, color = (:black, arrowOp), aspect = 1)
        else 
            apts = [Observable(npts[1]), Observable(npts[2])]
            arrows!(apts[1], apts[2], duVecs[1], duVecs[2], linewidth = arrowWidth, arrowsize = arrowHead, color = (:black, arrowOp), aspect = 1)
        end 

        if defects != "none"
            if defects == "Q"
                dirSoA = BerisEdwards.GetUnitDirectorFromTensor2DSoA(grid, nematicArray[1]) 
                wna = Analysis.WindingNumbersNematicPBC(grid, dirSoA)
                cut = 0.4
            else
                dirSoA = directorArray[1]
                wna = Analysis.WindingNumbers(grid, dirSoA)
                cut = 0.4
            end
            (xspV, yspV, xsmV, ysmV) = Analysis.CreateScatterFromWNA(wna, 1, cut)
            xsp = Observable(xspV)
            ysp = Observable(yspV)
            xsm = Observable(xsmV)
            ysm = Observable(ysmV)
            GLMakie.scatter!(xsp, ysp, markersize = markersize, marker = :circle, color = :black)
            GLMakie.scatter!(xsm, ysm, markersize = markersize, marker = :circle, color = :white)

            orFacA = 4
            nemDict = GetNematicOrientation(grid, 1, nematicArray, parameters["bcBE_X"], parameters["bcBE_X"])
            Makie.arrows!(nemDict["posPlus"], nemDict["plusU"],
                arrowsize = 0, linewidth = orFacA * arrowWidth, color = :black)
            Makie.arrows!(nemDict["posMin"], nemDict["minU1"],
                arrowsize = 0, linewidth = orFacA * arrowWidth, color = :white)
            Makie.arrows!(nemDict["posMin"], nemDict["minU2"],
                arrowsize = 0, linewidth = orFacA * arrowWidth, color = :white)
            Makie.arrows!(nemDict["posMin"], nemDict["minU3"],
                arrowsize = 0, linewidth = orFacA * arrowWidth, color = :white)

            if length(targetNematicArray) != 0
                (posListPlusXT, posListPlusYT, posListMinXT, posListMinYT) = GetNematicTrajectory(grid, 1, targetNematicArray, 
                    parameters["bcBE_X"], parameters["bcBE_X"])

                GLMakie.lines!(posListPlusXT, posListPlusYT, color = :black, linewidth = 4 * arrowWidth, linestyle = :dash)
                GLMakie.lines!(posListMinXT, posListMinYT, color = :white, linewidth = 4 * arrowWidth, linestyle = :dash)
            end

            (posListPlusX, posListPlusY, posListMinX, posListMinY) = GetNematicTrajectory(grid, 1, nematicArray, 
                    parameters["bcBE_X"], parameters["bcBE_X"])

                GLMakie.lines!(posListPlusX, posListPlusY, color = :black, linewidth = 4 * arrowWidth)
                GLMakie.lines!(posListMinX, posListMinY, color = :white, linewidth = 4 * arrowWidth)
        end

        if recording
            record(f, moviePath, 1:length(velocityArray)) do t
                UpdateDens!(t, grid, dens, col, nematicArray, activityArray, velocityArray, parameters)
                dens[] = dens[] .* cScaleFac
                UpdateDuVecs!(t, grid, duVecs, arrows, arrowFac, nematicArray, velocityArray, parameters)
                nApts = DecimateArrows!(grid, pts, duVecs, arrowSkip, halfOff)
                if arrows == "nem" 
                    apts[1][] = nApts[1]
                    apts[2][] = nApts[2]
                end
                if defects != "none"
                    if defects == "Q"
                        dirSoA = BerisEdwards.GetUnitDirectorFromTensor2DSoA(grid, nematicArray[t]) 
                        wna = Analysis.WindingNumbersNematicPBC(grid, dirSoA)
                        cut = 0.4
                    else
                        dirSoA = directorArray[t]
                        wna = Analysis.WindingNumbers(grid, dirSoA)
                        cut = 0.4
                    end
                    (xspV, yspV, xsmV, ysmV) = Analysis.CreateScatterFromWNA(wna, 1, cut)
                    xsp.val = xspV
                    ysp[] = yspV 
                    xsm.val = xsmV 
                    ysm[] = ysmV
                    UpdateNematicOrientation!(grid, nemDict, t, nematicArray, parameters["bcBE_X"], parameters["bcBE_X"])
   
                    UpdateNematicTrajectory!(grid, posListPlusX, posListPlusY, posListMinX, posListMinY, t, nematicArray, 
                        parameters["bcBE_X"], parameters["bcBE_X"], unPackFac)


                    if length(targetNematicArray) > 0
                        UpdateNematicTrajectory!(grid, posListPlusXT, posListPlusYT, posListMinXT, posListMinYT, t, targetNematicArray, parameters["bcBE_X"], parameters["bcBE_X"])
                    end 
                end
                sleep(sleepLength)
            end
        else
            for t in 1:length(velocityArray)
                UpdateDens!(t, grid, dens, col, nematicArray, activityArray, velocityArray, parameters)
                dens[] = dens[] .* cScaleFac
                UpdateDuVecs!(t, grid, duVecs, arrows, arrowFac, nematicArray, velocityArray, parameters)
                nApts = DecimateArrows!(grid, pts, duVecs, arrowSkip, halfOff)
                if arrows == "nem"
                    apts[1][] = nApts[1]
                    apts[2][] = nApts[2]
                end
                if defects != "none"
                    if defects == "Q"
                        dirSoA = BerisEdwards.GetUnitDirector2DSoA(grid, nematicArray[t]) 
                        wna = Analysis.WindingNumbersNematicPBC(grid, dirSoA)
                        cut = 0.9
                    else
                        dirSoA = directorArray[t]
                        wna = Analysis.WindingNumbers(grid, dirSoA)
                        cut = 0.4
                    end
                    (xspV, yspV, xsmV, ysmV) =  Analysis.CreateScatterFromWNA(wna, 1, cut)
                    xsp.val = xspV
                    ysp[] = yspV 
                    xsm.val = xsmV 
                    ysm[] = ysmV
                    UpdateNematicOrientation!(grid, nemDict, t, nematicArray, parameters["bcBE_X"], parameters["bcBE_X"])
                end
                sleep(sleepLength)
                current_figure()
            end
        end
    end # AnimateTrajectoryArrows()

    function StaticArrows(t, parameters,  velocityArray, nematicArray, activityArray;
        targetNematicArray = [],
        off = 0,
        arrows = "vel", col = "dens", defects = "none", 
        ar = 1,
        arrowFac = 1e0, arrowSkip = 1, arrowWidth = 1, arrowHead = 1, arrowOp = 1, markersize = 20,
        colorrange = (0.99, 1.001), recording = false, imagePath = "", res = 2000, cScaleFac = 1, pad = 1, cwidth = 1,
        fontsize = 35, ticks = [0], tickLabels = [""], fac = 10^6, xlabel = "", ylabel = "", clabel = "",
        display = true)

        grid = Analysis.GetGrid(parameters)
        (xs, ys, pts) = GetPts(grid)

        f = Figure(resolution = (res, ar * res), fontsize = fontsize, font = "Arial", dpi = 300, figure_padding = pad)
        ax = Axis(f[1, 1],
            xlabel = xlabel,
            ylabel = ylabel,
            xticks = (ticks, tickLabels),
            yticks = (ticks, tickLabels)
        )
        
        dens = GetDens(t, grid, col, nematicArray, activityArray, velocityArray, parameters)
        dens[] = dens[] .* cScaleFac
        hm = DrawHeatMapNS!(xs, ys, dens, col, colorrange)
        if length(off) == 1
            SetLimsNS!(ax, grid, off)
        else
            SetLimsNS!(ax, grid, 0)
            Makie.xlims!(ax, off[1], off[2])
            Makie.ylims!(ax, off[3], off[4])
        end
        GLMakie.Colorbar(f[1,2], hm, label = clabel, width = cwidth)
        duVecs = GetduVecs(t, grid, arrows, arrowFac, nematicArray, velocityArray, parameters)
        if arrows == "nem"
            halfOff = true 
        else
            halfOff = false 
        end
        apts = DecimateArrows!(grid, pts, duVecs, arrowSkip, halfOff)
        println(FVF(apts[1][1:10]))
        println(FVF(duVecs[1][1:10]))
        if arrows != "nem"
            arrows!(apts, duVecs, linewidth = arrowWidth, arrowsize = arrowHead, color = (:black, arrowOp))#, aspect = 1)
        else 
            arrows!(FVF(apts[1]), FVF(apts[2]), FVF(duVecs[1]), FVF(duVecs[2]), linewidth = arrowWidth, arrowsize = arrowHead, color = (:black, arrowOp))#, aspect = 1)
        end 

        if defects != "none"
            if defects == "Q"
                dirSoA = BerisEdwards.GetUnitDirectorFromTensor2DSoA(grid, nematicArray[t]) 
                wna = Analysis.WindingNumbersNematicPBC(grid, dirSoA)
                cut = 0.4
            else
                dirSoA = directorArray[t]
                wna = Analysis.WindingNumbers(grid, dirSoA)
                cut = 0.4
            end
            (xsp, ysp, xsm, ysm) =  Analysis.CreateScatterFromWNA(wna, 1, cut)
            GLMakie.scatter!(xsp, ysp, markersize = markersize, marker = :square, color = :black)
            GLMakie.scatter!(xsm, ysm, markersize = markersize, marker = :square, color = :white)

            orFacA = 8
            nemDict = GetNematicOrientation(grid, t, nematicArray, parameters["bcBE_X"], parameters["bcBE_X"])
            Makie.arrows!(nemDict["posPlus"], nemDict["plusU"],
                arrowsize = 0, linewidth = orFacA * arrowWidth, color = :black)
            Makie.arrows!(nemDict["posMin"], nemDict["minU1"],
                arrowsize = 0, linewidth = orFacA * arrowWidth, color = :white)
            Makie.arrows!(nemDict["posMin"], nemDict["minU2"],
                arrowsize = 0, linewidth = orFacA * arrowWidth, color = :white)
            Makie.arrows!(nemDict["posMin"], nemDict["minU3"],
                arrowsize = 0, linewidth = orFacA * arrowWidth, color = :white)

            if length(targetNematicArray) > 0
                (posListPlusXT, posListPlusYT, posListMinXT, posListMinYT) = GetNematicTrajectory(grid, t, targetNematicArray, 
                    parameters["bcBE_X"], parameters["bcBE_X"])

                GLMakie.lines!(posListPlusXT, posListPlusYT, color = :black, linewidth = 4 * arrowWidth, linestyle = :dot)
                GLMakie.lines!(posListMinXT, posListMinYT, color = :white, linewidth = 4 * arrowWidth, linestyle = :dot)
            end

            (posListPlusX, posListPlusY, posListMinX, posListMinY) = GetNematicTrajectory(grid, t, nematicArray, 
                    parameters["bcBE_X"], parameters["bcBE_X"])

                GLMakie.lines!(posListPlusX, posListPlusY, color = :black, linewidth = 4 * arrowWidth)
                GLMakie.lines!(posListMinX, posListMinY, color = :white, linewidth = 4 * arrowWidth)
        end


        if recording
            save(imagePath, f, px_per_unit = 3)
        end

        if display
            GLMakie.current_figure()
        else
            return ax
        end

    end # StaticArrowsNS()


    # function AnimateTrajectoryStreamlines(parameters,  velocityArray, nematicArray, activityArray;
    #     col = "dens", colorrange = (0.99, 1.001), recording = false, moviePath = "", sleepLength = 0.1, res = 2000, cScaleFac = 1,
    #     streamArrowSize = 0.1, streamLineWidth = 4.0, streamDensity = 3.0, streamStepSize = 0.01,
    #     fontsize = 35, ticks = [1], tickLabels = [""], fac = 10^6, xlabel = "", ylabel = "", clabel = "",
    #     display = true)

    #     grid = Analysis.GetGrid(parameters)
    #     (xs, ys, pts) = GetPts(grid)

    #     fx = grid.Nx / grid.Ny
    #     f = Figure(resolution = (res*fx, res), fontsize = fontsize, font = "Arial", dpi = 300)
    #     ax = Axis(f[1, 1],
    #         xlabel = xlabel,
    #         ylabel = ylabel,
    #         xticks = (ticks, tickLabels),
    #         yticks = (ticks, tickLabels)
    #     )

    #     dens = GetDens(1, grid, col, nematicArray, activityArray, velocityArray, parameters)
    #     dens[] = dens[] .* cScaleFac
    #     #dens[] = (dens[] .- 1) .* cScaleFac
    #     hm = DrawHeatMapNS!(xs, ys, dens, col, colorrange)
    #     SetLimsNS!(ax, grid)
    #     GLMakie.Colorbar(f[1,2], hm, label = clabel)
    #     streamFunction = GetStreamFunction(grid, velocityArray)
    #     ff = Observable(Base.Fix2(streamFunction, 1))
    #     GLMakie.streamplot!(ff, 1:.1:grid.Nx, 1:.1:grid.Ny; arrow_size = streamArrowSize, linewidth = streamLineWidth,
    #         density = streamDensity, stepsize = streamStepSize, colormap = :grays)

    #     if recording
    #         record(f, moviePath, 1:length(velocityArray)) do t
    #             UpdateDens!(t, grid, dens, col, nematicArray, activityArray, velocityArray, parameters)
    #             dens[] = dens[] .* cScaleFac
    #             ff[] = Base.Fix2(streamFunction, t)
    #             sleep(sleepLength)
    #             current_figure()
    #         end
    #     else
    #         for t in 1:length(velocityArray)
    #             UpdateDens!(t, grid, dens, col, nematicArray, activityArray, velocityArray, parameters)
    #             dens[] = dens[] .* cScaleFac
    #             ff[] = Base.Fix2(streamFunction, t)
    #             sleep(sleepLength)
    #             current_figure()
    #         end
    #     end

    # end # AnimateTrajectoryStreamlines()

    # function StaticStreamlines(t, parameters,  velocityArray, nematicArray, activityArray;
    #     col = "dens", stream = "vel", colorrange = (0.99, 1.001), recording = false, imagePath = "", res = 2000, cScaleFac = 1,
    #     streamArrowSize = 0.1, streamLineWidth = 4.0, streamDensity = 3.0, streamStepSize = 0.01,
    #     fontsize = 35, ticks = [1], tickLabels = [""], fac = 10^6, xlabel = "", ylabel = "", clabel = "",
    #     display = true)

    #     grid = Analysis.GetGrid(parameters)
    #     (xs, ys, pts) = GetPts(grid)

    #     fx = grid.Nx / grid.Ny
    #     f = Figure(resolution = (res*fx, res), fontsize = fontsize, font = "Arial", dpi = 300)
    #     ax = Axis(f[1, 1],
    #         xlabel = xlabel,
    #         ylabel = ylabel,
    #         xticks = (ticks, tickLabels),
    #         yticks = (ticks, tickLabels)
    #     )

    #     dens = GetDens(t, grid, col, nematicArray, activityArray, velocityArray, parameters)
    #     dens[] = dens[] .* cScaleFac
    #     #dens[] = (dens[] .- 1) .* cScaleFac
    #     hm = DrawHeatMapNS!(xs, ys, dens, col, colorrange)
    #     SetLimsNS!(ax, grid)
    #     GLMakie.Colorbar(f[1,2], hm, label = clabel)
    #     if stream != "vel"
    #         if stream == "BE"
    #             velocityArray = [BerisEdwards.GetUnitDirectorFromTensor2DSoA(grid, nematicArray[t]) for t = 1:length(nematicArray)]
    #         elseif stream == "divS"
    #             velocityArray = [Analysis.DivS(grid, sigmaVEArray[t], parameters["bcVE_X"], parameters["bcVE_Y"]) for t = 1:length(sigmaVEArray)]
    #         else
    #             println("stream not recognized")
    #         end
            
    #     end
    #     streamFunction = GetStreamFunction(grid, velocityArray)
    #     ff = Base.Fix2(streamFunction, t)
      
    #     GLMakie.streamplot!(ff, 1:.1:grid.Nx, 1:.1:grid.Ny; arrow_size = streamArrowSize, linewidth = streamLineWidth,
    #     density = streamDensity, stepsize = streamStepSize, colormap = :grays)

    #     if recording
    #         GLMakie.save(imagePath, f, px_per_unit = 3)
    #     end

    #     if display
    #         current_figure()
    #     else
    #         return ax
    #     end
    # end # StaticStreamlinesNS


end # module
