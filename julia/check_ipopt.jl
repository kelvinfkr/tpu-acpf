# Cross-check the Julia reference against an independently formulated AC/IPOPT solve.
using JSON, SHA, PowerModels, Ipopt
PowerModels.silence()
function run(root,outfile)
    results=[]
    for row in JSON.parsefile(joinpath(root,"manifest.json"))
        row["scenario"] in ("base","heavy","n1") || continue
        input=read(joinpath(root,row["input"]))
        @assert bytes2hex(sha256(input)) == row["sha256"]
        d=JSON.parse(String(input))
        ref=JSON.parsefile(joinpath(root,"julia",row["grid"],row["scenario"]*".json"))
        sol=PowerModels.solve_ac_pf(d,PowerModels.optimizer_with_attributes(Ipopt.Optimizer,"print_level"=>0,"sb"=>"yes","tol"=>1e-10))
        ok=string(sol["termination_status"]) in ("LOCALLY_SOLVED","OPTIMAL")
        rec=Dict{String,Any}("grid"=>row["grid"],"scenario"=>row["scenario"],"sha256"=>row["sha256"],"status"=>string(sol["termination_status"]))
        if ok && ref["status"]=="ok"
            s=sol["solution"]
            PowerModels.update_data!(d,s)
            f=PowerModels.calc_branch_flow_ac(d)["branch"]
            v=[s["bus"][string(i)]["vm"]*cis(s["bus"][string(i)]["va"]) for i in ref["bus_id"]]
            vr=ref["vm"].*cis.(ref["va"])
            rec["phasor_max_pu"]=maximum(abs.(v-vr))
            rec["terminal_max_mw_or_mvar"]=maximum(abs(f[string(k)][label]-ref["flow"][j][idx]) for (j,k) in enumerate(ref["branch_id"]) for (idx,label) in enumerate(["pf","qf","pt","qt"]))*d["baseMVA"]
        end
        push!(results,rec)
        println(row["grid"]," ",row["scenario"]," ",rec["status"]);flush(stdout)
    end
    mkpath(dirname(abspath(outfile)))
    open(outfile,"w") do io
        JSON.print(io,Dict("julia"=>string(VERSION),"powermodels"=>string(pkgversion(PowerModels)),"ipopt_jl"=>string(pkgversion(Ipopt)),"cases"=>results),2)
    end
end
run(ARGS[1],ARGS[2])
