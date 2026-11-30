using PowerModels, JSON, SHA, LinearAlgebra, Statistics
PowerModels.silence()
BLAS.set_num_threads(1)

function loadcase(folder; fixed_hvdc=false)
    network_file = joinpath(folder, "network.json")
    if !isfile(network_file)
        source = only(filter(p -> endswith(p, ".m"), readdir(folder; join=true)))
        data = PowerModels.parse_file(source)
        offline = Set(parse(Int, k) for (k, b) in data["bus"] if b["bus_type"] == 4)
        filter!(kv -> !(parse(Int, kv.first) in offline), data["bus"])
        fields = [("gen", "gen_bus", "gen_status"), ("load", "load_bus", "status"),
                  ("shunt", "shunt_bus", "status")]
        for (table, node, status) in fields
            filter!(kv -> !(kv.second[node] in offline) && kv.second[status] != 0, data[table])
        end
        filter!(data["branch"]) do kv
            branch = kv.second
            return !(branch["f_bus"] in offline || branch["t_bus"] in offline) && branch["br_status"] != 0
        end
        if fixed_hvdc
            links = pop!(data, "dcline")
            data["dcline"] = Dict{String,Any}()
            data["fixed_dc_links"] = links
            index = maximum(parse.(Int, collect(keys(data["load"]))))
            for link in values(links)
                link["br_status"] == 0 && continue
                for (bus, p, q) in (("f_bus", "pf", "qf"), ("t_bus", "pt", "qt"))
                    index += 1
                    data["load"][string(index)] = Dict{String,Any}(
                        "index" => index, "load_bus" => link[bus], "status" => 1,
                        "pd" => link[p], "qd" => link[q], "fixed" => true,
                    )
                end
            end
        end
        for component in PowerModels.calc_connected_components(data)
            buses = [data["bus"][string(i)] for i in component]
            slack_angle = only(b["va"] for b in buses if b["bus_type"] == 3)
            for b in buses
                b["va"] -= slack_angle
                b["vm_start"] = b["vm"]
                b["va_start"] = b["va"]
            end
        end
        open(io -> JSON.print(io, data), network_file, "w")
    end
    data = JSON.parsefile(network_file)
    if fixed_hvdc
        haskey(data, "fixed_dc_links") || error("Missing fixed HVDC terminal schedule")
    else
        length(PowerModels.calc_connected_components(data)) == 1 || error("Scale case must be connected")
    end
    return data
end

function solve_one(data, base, profile)
    p, q = profile
    for (i, load) in data["load"]
        get(load, "fixed", false) && continue
        load["pd"] = base["load"][i]["pd"] * p
        load["qd"] = base["load"][i]["qd"] * q
    end
    for (i, gen) in data["gen"]
        gen["pg"] = base["gen"][i]["pg"] * p
        gen["qg"] = base["gen"][i]["qg"] * q
    end
    return PowerModels.compute_ac_pf(data; ftol=1e-9, xtol=0.0, iterations=60)
end

function run_reference(folder; fixed_hvdc=false)
    base = loadcase(folder; fixed_hvdc)
    bus = sort(parse.(Int, collect(keys(base["bus"]))))
    profiles = JSON.parsefile(joinpath(folder, "profiles.json"))
    data = deepcopy(base)
    n, ns = length(bus), length(profiles)
    first = @elapsed solve_one(data, base, profiles[1])
    times, success = Float64[], Bool[]
    open(joinpath(folder, "julia_v.f64"), "w") do io
        for (i, profile) in enumerate(profiles)
            result = nothing
            elapsed = @elapsed result = solve_one(data, base, profile)
            push!(times, elapsed)
            ok = result["termination_status"]
            push!(success, ok)
            if ok
                solution = result["solution"]["bus"]
                for key in ("vm", "va")
                    write(io, Float64[solution[string(j)][key] for j in bus])
                end
            else
                write(io, fill(NaN, 2*n))
            end
            if i % 64 == 0
                println(basename(folder), " Julia ", i, "/", ns)
                flush(stdout)
            end
        end
    end
    nth, parallel_n = min(Threads.nthreads(), ns), min(32, ns)
    workers = [deepcopy(base) for _ in 1:nth]
    threaded_ok = fill(false, parallel_n)
    threaded = @elapsed begin
        Threads.@threads :static for k in 1:nth
            for i in k:nth:parallel_n
                threaded_ok[i] = solve_one(workers[k], base, profiles[i])["termination_status"]
            end
        end
    end
    files = ["network.json", "profiles.json", "julia_v.f64"]
    hashes = Dict(f => bytes2hex(open(sha256, joinpath(folder, f))) for f in files)
    info = Dict(
        "julia" => string(VERSION), "powermodels" => string(pkgversion(PowerModels)),
        "buses" => n, "profiles" => ns, "valid" => success, "ordered_bus_ids" => bus,
        "first_s" => first, "steady_serial_total_s" => sum(times),
        "serial_ms_median" => 1000*median(times), "serial_ms_p95" => 1000*quantile(times, .95),
        "serial_valid_per_s" => sum(success)/sum(times), "thread_count" => nth,
        "threaded_profiles" => parallel_n, "threaded_s" => threaded,
        "threaded_valid_per_s" => sum(threaded_ok)/threaded, "sha256" => hashes,
    )
    open(io -> JSON.print(io, info), joinpath(folder, "julia_timing.json"), "w")
    println(basename(folder), " reference done ", sum(success), "/", ns, " at ",
            round(info["serial_valid_per_s"], digits=2), " solves/s")
    flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    fixed_hvdc = "--fixed-hvdc" in ARGS
    foreach(filter(!=("--fixed-hvdc"), ARGS)) do folder
        run_reference(folder; fixed_hvdc)
    end
end
